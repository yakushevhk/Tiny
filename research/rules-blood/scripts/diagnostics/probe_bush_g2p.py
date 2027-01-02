# Controlled explicit-G2P coverage test for the missing proper noun `буш`.
# Hypothesis: the false target `больше` survives partly because the correct competitor
# is absent from the MFA pronunciation lexicon, not because acoustics prefer it.
exec(open('/tmp/probe_competitor_scan_matrix.py').read().split('\ncases=')[0])
entries=dict(entries)
for w,ph in [('буш',['b','u','ʂ']),('буша',['b','u','ʂ','ə']),('джордж',['dʒ','o','r','dʒ'])]:
 entries[w]=ph
print('manual entries', {w:entries[w] for w in ['буш','буша','джордж']})
out,miss=scan_window('ru-0020-1622',['больше','буш','буша','джордж','приветствовал','это','заявление'],390,540,0.0)
print('scan',out,'missing',miss,flush=True)
