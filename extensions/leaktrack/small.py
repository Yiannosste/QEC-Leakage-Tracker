"""Builds a decoder in a child process and keeps only the arrays that the engine needs: the same numbers with less memory.
The Python lists of a long d = 7 run take gigabytes, the engine needs a few hundred megabytes at most."""
import os,pickle,tempfile,time,random,traceback,fcntl
LOCK=os.path.join(tempfile.gettempdir(),'leaktrack_build.lock')
NEED=('mech','key','nd','nq','R','F','W','np','mp','pB','pD','T','ms','ps','ip3','xyz')
def slim(m):
    d=m.__dict__; x=m.__class__.__new__(m.__class__); x.__setstate__({k:d[k] for k in NEED if k in d and k!='mech'}); x.mech=range(len(m.mech)); return x      # the engine only asks how many error classes there are
def free(): return int([x for x in open('/proc/meminfo') if x.startswith('MemAvailable')][0].split()[1])/1e6
def build(make,room=3.):
    """make() returns (model, arguments). Waits until there is some memory left (room, in GB). Only one process builds at a time"""
    with open(LOCK,'w') as k:
        fcntl.flock(k,fcntl.LOCK_EX)
        while free()<room: time.sleep(5+5*random.random())
        f=tempfile.mktemp(suffix='.pkl'); pid=os.fork()
        if pid==0:
            try: m,a=make(); pickle.dump((slim(m),a),open(f,'wb'),4); os._exit(0)
            except BaseException: traceback.print_exc(); os._exit(1)
        assert os.waitpid(pid,0)[1]==0,'the build failed'
    m,a=pickle.load(open(f,'rb')); os.remove(f); return m,a
