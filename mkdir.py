import os
from constants import *

superdir = LOGS_DIR.split('/')[0]
os.makedirs(superdir, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

for method in ['vanilla', 'icm', 'bnn-icm']:
    os.makedirs(LOGS_DIR + f'/{method}', exist_ok=True)
    os.makedirs(RESULTS_DIR + f'/{method}', exist_ok=True)