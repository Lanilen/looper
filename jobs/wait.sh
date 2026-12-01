# wait.sh JOB: wait for a Windmill job, print success and notes
J=$1; for i in $(seq 1 1440); do r=$(ssh xandros-claude "python3 ~/bin/wm-claude.py GET jobs_u/completed/get_result_maybe/$J" 2>/dev/null); echo "$r" | grep -q '"completed":true' && break; sleep 30; done
echo "$r" | python3 -c "import json,sys; d=json.load(sys.stdin); r=d.get('result'); r=json.loads(r) if isinstance(r,str) else r; print(d.get('success'), (r or {}).get('notes'))"
