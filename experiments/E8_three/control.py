import run
assert run.bits==8
run.start=run.time.perf_counter()
run.trial(1,'BP',3.,.1,True,100)
with run.ThreadPoolExecutor(10) as pool:
    run.batch(pool,[(s,'BP',3.,.1) for s in range(48000,48100)],'control')
