# Usage: source env.sh   (from the folder "code")
export PROJECT=$(cd .. && pwd)
export DATA_DIR=$PROJECT/data
export PYTHONPATH=$PROJECT/code
export OMP_NUM_THREADS=1
mkdir -p $DATA_DIR $PROJECT/results
