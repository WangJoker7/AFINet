# AFINet

# Requirements
python 3.7 + pytorch 1.9.0 + imageio 2.22.2
# Saliency maps
We provide saliency maps of [our AFINet](https://pan.baidu.com/s/1xWsZJncKTJEBnK3HbiIMtg) (code:AFIN) on ORSSD, EORSSD and ORSI-4199 datasets.
# Training
Modify paths of datasets, then run train_AFINet.py.  
Note: For AFINet.py, we provide the pre-trained model and weight for the backbone network MobileNet V3 in './model/'.
# Pre-trained model and testing
Put the pre-trained models in './models/', then run test_AFINet.py.
# Evaluation Tool
You can use the [evaluation tool (MATLAB version)](https://github.com/MathLee/MatlabEvaluationTools) to evaluate the above saliency maps.
