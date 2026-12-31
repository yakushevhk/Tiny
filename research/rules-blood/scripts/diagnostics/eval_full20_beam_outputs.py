# Direct full20k beam output metrics from per-row stdout logs.
import glob,ast,re,collections,os
rows=[];refs_total=0;tp=fp=0;negfa=collections.defaultdict(int);poshit=set();posrows=set();negrows=set()
for f in glob.glob('/tmp/beamfull20-*.out'):
 ii=int(os.path.basename(f).split('-')[1].split('.')[0]);txt=open(f).read();m=re.search(r'^ROW (\S+) refs (\[.*?\]) targets (\[.*?\]) words (.*)$',txt,re.M)
 if not m:continue
 row,refs,targets,words=m.group(1),ast.literal_eval(m.group(2)),ast.literal_eval(m.group(3)),m.group(4)
 refs_total+=len(refs);good=sum(x[3] for x in targets);bad=len(targets)-good;tp+=good;fp+=bad
 if refs:posrows.add(ii)
 else:negrows.add(ii)
 if good:poshit.add(ii)
 if bad and not refs:negfa[ii]+=bad
 rows.append((ii,row,refs,targets,words))
print('rows',len(rows),'refs',refs_total,'strictTP',tp,'FP',fp,'positive rows with hit',len(poshit),'/',len(posrows),'targetfree FA rows',sum(bool(negfa[i]) for i in negrows),'/',len(negrows),'negfaevents',sum(negfa.values()))
print('targetfree detail')
for ii,row,refs,targets,words in sorted(rows):
 if not refs:print(ii,row,'targets',targets,'words',words[:180])
print('positive misses')
for ii,row,refs,targets,words in sorted(rows):
 if refs and not any(x[3] for x in targets):print(ii,row,'refs',refs,'targets',targets,'words',words[:180])
