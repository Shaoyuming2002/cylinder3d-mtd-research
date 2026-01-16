import numpy as np


# Ours: fill these from your eval logs (averaged over severity 1..5 for each corruption)
Cylinder3D_semkittiC = {
    'clean':            [62.82],   # your clean mIoU
    'fog':              [43.42],
    # 'wet_ground':       [55.30],
    # 'snow':             [54.20],
    # 'motion_blur':      [33.00],
    # 'beam_missing':     [56.00],
    # 'crosstalk':        [57.80],
    # 'incomplete_echo':  [53.60],
    # 'cross_sensor':     [45.00],
}

# Baseline from Robo3D (mIoU, one number per corruption)
MinkUNet_18_cr10 = {
    'clean':            [62.76],
    'fog':              [55.87],
    # 'wet_ground':       [53.99],
    # 'snow':             [53.28],
    # 'motion_blur':      [32.92],
    # 'beam_missing':     [56.32],
    # 'crosstalk':        [58.34],
    # 'incomplete_echo':  [54.43],
    # 'cross_sensor':     [46.05],
}



def calculate_mCE(model, baseline):
    score = [model[key][0] for key in model.keys() if key != 'clean']
    score = 100 - np.array(score)
    score_baseline = [baseline[key][0] for key in baseline.keys() if key != 'clean']
    score_baseline = 100 - np.array(score_baseline)
    CE = score / score_baseline

    mCE = np.mean(CE)
    print("mCE: {:.2f}%.".format(mCE * 100))
    CE = np.round(CE * 100, 2)
    print("CE: {}.".format(CE))

    return mCE, CE


def calculate_mRR(model):
    score = [model[key][0] for key in model.keys() if key != 'clean']
    score = np.array(score)
    RR = score / model['clean'][0]

    mRR = np.mean(RR)
    print("mRR: {:.2f}%.".format(mRR * 100))
    RR = np.round(RR * 100, 2)
    print("RR: {}.".format(RR))

    return mRR, RR

mCE, CE = calculate_mCE(Cylinder3D_semkittiC, MinkUNet_18_cr10)
mRR, RR = calculate_mRR(Cylinder3D_semkittiC)