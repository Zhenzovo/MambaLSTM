# MambaLSTM

## Install

```bash
pip install -r requirements.txt
```

## Train

```bash
cd MambaLSTM

python main.py --dataset CHI
python main.py --dataset NYC
python main.py --dataset USA

python main.py --dataset CHI --rush
python main.py --dataset NYC --rush
python main.py --dataset USA --rush
```

Common optional arguments:

```bash
python main.py --dataset CHI --epochs 200 --batch-size 32
```

The `--rush` flag means the evaluation during peak hours.
