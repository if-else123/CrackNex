import os, sys, json, subprocess
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CKPT = {
 0: 'outdir/ablation_6k/%s/aspp_ssp/seed0/resnet50_1shot_aspp_ssp_final.pth',
 1: 'paper2/outdir/p1/%s/SV_%s_H_s1_seed1/resnet50_1shot_aspp_ssp_final.pth',
 2: 'paper2/outdir/p1/%s/SV_%s_H_s1_seed2/resnet50_1shot_aspp_ssp_final.pth',
}
# 裂缝类 IoU 端点需要 k=1（P9 已有 k=10）。每个数据集先复跑 seed0 k1 作正对照。
for ds in ('DeepCrack','CrackForest','LCSD'):
    for seed in (0,1,2):
        rel = CKPT[seed] % (ds, ds) if seed else CKPT[seed] % ds
        tag = 'k1_clean_seed%d' % seed
        save = os.path.join('paper2','results','p9',ds,tag)
        if os.path.exists(os.path.join(save,'metrics.json')):
            print('SKIP', ds, tag); continue
        cmd = [sys.executable,'paper2/scripts/p8_metrics.py',
               '--data-root','./Datasets_CrackNex/%s'%ds,'--dataset',ds,
               '--shot','1','--rules','A,B,C,C2','--condition','clean',
               '--path',rel,'--savepath',save,'--tol','0.011']
        # seed0 加正对照
        ctl = os.path.join(ROOT,'paper2/results/p0/%s/H_shot1/k1/summary.json'%ds) if ds!='LCSD' \
              else os.path.join(ROOT,'paper2/results/p1/EVAL_LCSD_H_s1/k1/summary.json')
        if seed==0 and os.path.exists(ctl):
            cmd += ['--control', os.path.relpath(ctl,ROOT).replace(os.sep,'/')]
        print(' '.join(cmd), flush=True)
        rc = subprocess.call(cmd, cwd=ROOT)
        if seed==0 and rc==0:
            mf=os.path.join(ROOT,save,'metrics.json')
            if os.path.exists(mf):
                d=json.load(open(mf,encoding='utf-8'))
                print('  seed0 control diff', d['control']['abs_diff'], 'pass', d['control']['pass'])
print('P9 k1 seed fill done')
