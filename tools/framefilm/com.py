import renderdoc as rd, json, os, traceback, struct, time
D='E:/claude-scratch/frameanim4/'
def run(name,fn):
    log=open(D+name+'.log','w')
    def P(*a): log.write(' '.join(str(x) for x in a)+'\n'); log.flush()
    try:
        cap=rd.OpenCaptureFile(); cap.OpenFile('C:/mgem/morrowind64/forge_frame_capture.rdc','',None)
        r,c=cap.OpenCapture(rd.ReplayOptions(),None); P(r)
        fn(c,P)
    except Exception: P(traceback.format_exc())
    P('FIN'); log.close(); os._exit(0)
