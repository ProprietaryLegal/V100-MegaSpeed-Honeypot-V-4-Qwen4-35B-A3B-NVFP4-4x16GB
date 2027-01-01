#!/usr/bin/env bash
# Kept at its old path, for pages that still lead here.
cat >&2 <<'END'
This script belonged to our package of December 27, 2026, which left the main branch on January 1, 2027.
What this repository starts now is our own engine, on four cards with NVLink. It fetches the weights itself:

    ./run.sh 0 1 2 3                  RadixArk's weights
    WEIGHTS=pli ./run.sh 0 1 2 3      our own

If you have the package installed here, or your cards have no NVLink, this brings it back:

    git checkout -f e1aad468457c874093b96be59999d79ac790dcc8

Then give the same commands again.
END
exit 1
