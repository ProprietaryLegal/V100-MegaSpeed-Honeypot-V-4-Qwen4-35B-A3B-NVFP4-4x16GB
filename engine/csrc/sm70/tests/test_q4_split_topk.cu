// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// FP64 order on the entire shard, including ties, sparse masks and tile boundaries.
// --head reads the real [62080,2048] FP16 output table on stdin. Each column
// is an exact projection of a coordinate vector. Also compare seeded TP draws.
#include "moe_nvfp4_fixture.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

namespace {
using moe_fixture::DevBuf;
constexpr int V = 62080, N = 8, P = 4, K = 20;
struct Pair {
  double v;
  int id;
  bool operator<(const Pair& b) const { return v == b.v ? id < b.id : v > b.v; }
};

template <class T>
T* upload(DevBuf& buf, const std::vector<T>& data, OnecatStream stream) {
  CHECK_OK(onecat_memcpy_h2d_async(buf.ptr, data.data(), data.size() * sizeof(T), stream));
  return static_cast<T*>(buf.ptr);
}

int run(OnecatSession sess, OnecatStream stream, bool head, bool spoil) {
  std::vector<half> x(V*N*P), col(2048);
  for (int j = 0; j < V; ++j) {
    if (head && std::fread(col.data(), sizeof(half), 2048, stdin) != 2048) {
      std::fprintf(stderr,"incomplete FP16 head at row %d\n",j);
      return 2;
    }
    for (int i = 0; i < P*N; ++i) {
      double z = (j*71 + i*177) % 30001 - 15000;
      if (head) z = __half2float(col[(i*61)%2048]);
      else switch (i%N) {
        case 0: z = j % 2 ? -0.0 : 0.0; break;
        case 1: z = j % 25000 ? -INFINITY : j; break;
        case 2: z = -INFINITY; break;
        case 3: z = j % 2 ? NAN : -j; break;
        case 4: z = j % (V/8) < 2 || j % (V/8) == V/8-1 ? 1 : -1; break;
        case 5: z = (i/N==2 && j>=V-K) ? 9 : -3; break;
        case 6: z = 1.0 + j % 71 / 2048.0; break;
      }
      x[i*V+j]=__float2half(static_cast<float>(z));
    }
  }
  DevBuf dx(sess,x.size()*2), scratch(sess,320*N*4), old(sess,130*N*P*4),
      fresh(sess,42*N*P*4), dt(sess,N*4), dp(sess,N*4), dk(sess,N*4), dm(sess,N*4),
      draws(sess,2*64*N*4);
  const auto* logits=upload(dx,x,stream);
  std::vector<float> t(N,1), p(N,0.95f), m(N,0);
  std::vector<int> k(N,K);
  if (!head) { t[0]=0; p[6]=0.3f; m[4]=0.1f; }
  OnecatTpMergeSampleDesc a{};
  a.tp_size=P; a.num_rows=N;
  a.temperatures=upload(dt,t,stream); a.top_ps=upload(dp,p,stream);
  a.top_ks=upload(dk,k,stream); a.min_ps=upload(dm,m,stream);
  auto local=[&](int shard, bool split) {
    OnecatLocalTopkDesc d{};
    d.logits=logits+shard*N*V;
    d.num_rows=N; d.rows_per_seq=1; d.local_vocab_size=V; d.vocab_offset=shard*V;
    d.k=split?K:64;
    d.out_packed=static_cast<uint32_t*>(split?fresh.ptr:old.ptr)+shard*N*(2*d.k+2);
    if (split) {
      CHECK_OK(onecat_local_bounded_topk_fp16(&d,scratch.ptr,320*N*4,stream));
    } else {
      d.temperatures=a.temperatures;
      CHECK_OK(onecat_local_topk_fp16(&d,stream));
    }
  };
  for (int r=0;r<P;++r) { local(r,false); local(r,true); }
  for (int j=0;j<128;++j) {
    a.gathered_packed=static_cast<uint32_t*>(j%2?fresh.ptr:old.ptr);
    a.k=j%2?K:64; a.seed=1+j/2; a.out_token_ids=static_cast<int*>(draws.ptr)+j*N;
    CHECK_OK(onecat_tp_merge_topk_and_sample(&a,stream));
  }
  std::vector<int> ids(128*N);
  std::vector<uint32_t> got(42*N*P);
  CHECK_OK(onecat_memcpy_d2h_async(ids.data(),draws.ptr,ids.size()*4,stream));
  CHECK_OK(onecat_memcpy_d2h_async(got.data(),fresh.ptr,got.size()*4,stream));
  CHECK_OK(onecat_stream_sync(stream));
  if (spoil) got[K]^=1;
  int bad=0, diffs=0;
  for (int i=0;i<N*P;++i) {
    std::vector<Pair> row;
    for (int j=0;j<V;++j) {
      const double z=__half2float(x[i*V+j]);
      if (std::isfinite(z)) row.push_back({z,(i/N)*V+j});
    }
    row.resize(std::max<size_t>(K,row.size()),{-INFINITY,-1});
    std::partial_sort(row.begin(),row.begin()+K,row.end());
    for (int j=0;j<K;++j) {
      float value;
      std::memcpy(&value,&got[i*42+j],4);
      const int id=static_cast<int>(got[i*42+K+j]);
      if ((id!=row[j].id || value!=row[j].v) && ++bad==1)
        std::fprintf(stderr,"row=%d pos=%d got=(%d,%g) want=(%d,%g)\n",
                     i,j,id,value,row[j].id,row[j].v);
    }
  }
  for (int j=0;j<64;++j)
    for (int i=0;i<N;++i)
      diffs+=ids[j*2*N+i]!=ids[(j*2+1)*N+i];
  std::printf("640 ranked pairs, %d wrong. 512 draws, %d changed\n",bad,diffs);
  if (bad || diffs) return 1;

  OnecatEvent begin{}, end{};
  CHECK_OK(onecat_event_create(sess,true,&begin));
  CHECK_OK(onecat_event_create(sess,true,&end));
  float times[2][7]{};
  for (int lap=0;lap<7;++lap) {
    for (int j=0;j<2;++j) {
      const int split=(j+lap)%2;
      CHECK_OK(onecat_event_record(begin,stream));
      for (int rep=0;rep<64;++rep) local(rep%P,split);
      CHECK_OK(onecat_event_record(end,stream));
      CHECK_OK(onecat_event_sync(end));
      CHECK_OK(onecat_event_elapsed_us(begin,end,&times[split][lap]));
      times[split][lap]/=64;
    }
  }
  for (auto& row:times) std::sort(row,row+7);
  std::printf("MEASURED one GPU, 8 rows, median of 7 x 64, base %.2f us, split %.2f us\n",
              times[0][3],times[1][3]);
  onecat_event_destroy(begin); onecat_event_destroy(end);
  return 0;
}
}  // namespace

int main(int argc,char** argv) {
  const bool head=argc==2 && std::strcmp(argv[1],"--head")==0;
  const bool spoil=argc==2 && std::strcmp(argv[1],"--spoil")==0;
  if (argc!=1 && !head && !spoil) return 2;
  OnecatSession sess{};
  CHECK_OK(onecat_session_create(0,&sess));
  const int rc=run(sess,onecat_session_compute_stream(sess),head,spoil);
  onecat_session_destroy(sess);
  std::puts(rc?"FAILED":"PASSED");
  return rc;
}
