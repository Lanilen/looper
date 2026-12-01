# sub.sh NAME: submit jobs/NAME.sh as a Windmill preview job (tag $TAG, default perseus since 12-02: Kallista is the user's; TAG=kallista only on their say), print the job id
S=$(dirname "$(readlink -f "$0")")
body=$(python3 -c "import json,sys;print(json.dumps({'content':open('$S/$1.sh').read(),'language':'bash','tag':'${TAG:-perseus}','args':{},'path':'u/claude/$1'}))")
ssh xandros-claude "python3 ~/bin/wm-claude.py POST jobs/run/preview $(printf '%q' "$body")"
