#!/bin/zsh
# One typed command on the real arm with both camera feeds saved twice a second. argv: out_dir "command" [extra rocky args]
# Run only after the dry run and the sim rehearsal have been read (CLAUDE.md rule 3).
R=$1; CMD=$2; shift 2
mkdir -p $R; rm -f $R/done
( i=0; while [ ! -f $R/done ]; do n=$(printf %04d $i); cp runs/cameras/feed_overhead.jpg $R/o_$n.jpg 2>/dev/null; cp runs/cameras/feed_side.jpg $R/s_$n.jpg 2>/dev/null; i=$((i+1)); sleep 0.5; done ) &
uv run rocky --backend real do "$CMD" --gemini-mode auto --arm --max-speed 0.4 "$@" > $R/out.txt 2>&1
echo "exit $?"
touch $R/done; wait
cp runs/cameras/feed_overhead.jpg $R/after_overhead.jpg; cp runs/cameras/feed_side.jpg $R/after_side.jpg
