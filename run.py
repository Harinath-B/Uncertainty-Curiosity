import numpy as np
from a3c import train, setup_logger
import logging
import multiprocessing as mp
import os

from constants import *
from mkdir import *

if mp.get_start_method(allow_none=True) is None:
    mp.set_start_method('spawn')

if __name__ == '__main__':
    pipeline_logger = setup_logger('pipeline', f'{LOGS_DIR}/pipeline.log')
    pipeline_logger.info("Starting A3C training pipeline")
    
    try:
        # Train vanilla A3C
        os.makedirs(f"{LOGS_DIR}/vanilla", exist_ok=True)
        vanilla_logger = setup_logger('vanilla', f'{LOGS_DIR}/vanilla.log')
        pipeline_logger.info("Training vanilla A3C")
        rewards_vanilla = train(method='vanilla', logger=vanilla_logger)
        np.save(f'{RESULTS_DIR}/redundant_results_vanilla.npy', rewards_vanilla)
        pipeline_logger.info("Vanilla A3C training completed")

        # Train A3C with ICM
        os.makedirs(f"{LOGS_DIR}/icm", exist_ok=True)
        icm_logger = setup_logger('icm', f'{LOGS_DIR}/icm.log')
        pipeline_logger.info("Training A3C with ICM")
        rewards_icm = train(method='icm', logger=icm_logger)
        np.save(f'{RESULTS_DIR}/redundant_results_icm.npy', rewards_icm)
        pipeline_logger.info("A3C with ICM training completed")

        # Train A3C with BNN-ICM
        os.makedirs(f"{LOGS_DIR}/bnn-icm", exist_ok=True)
        bnn_icm_logger = setup_logger('bnn-icm', f'{LOGS_DIR}/bnn-icm.log')
        pipeline_logger.info("Training A3C with BNN-ICM")
        rewards_bnn_icm = train(method='bnn-icm', logger=bnn_icm_logger)
        np.save(f'{RESULTS_DIR}/redundant_results_bnn_icm.npy', rewards_bnn_icm)
        pipeline_logger.info("A3C with BNN-ICM training completed")

        pipeline_logger.info("All training methods completed successfully")
    except Exception as e:
        pipeline_logger.error(f"Training pipeline failed: {str(e)}")
        raise

    