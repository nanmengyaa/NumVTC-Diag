"""Import pure Stage 1 helpers while leaving their frozen output roots untouched."""
import importlib.util
import sys
from common import ROOT

directory=ROOT/'exp_revision/scripts/stage1_v3'

def source(name,filename):
    spec=importlib.util.spec_from_file_location(name,directory/filename)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def load():
    names=('common','prepare_lm_jobs')
    saved={key:sys.modules.get(key) for key in names}
    try:
        base=source('frozen_stage1_common','common.py')
        sys.modules['common']=base
        jobs=source('frozen_stage1_prepare','prepare_lm_jobs.py')
        sys.modules['prepare_lm_jobs']=jobs
        scorer=source('frozen_stage1_scorer','score_text_lm_v4.py')
        contrasts=source('frozen_stage1_contrasts','01_prior_decomposition.py')
        return base,jobs,scorer,contrasts
    finally:
        for name,value in saved.items():
            if value is None:
                sys.modules.pop(name,None)
            else:
                sys.modules[name]=value
