.PHONY: test demo digits cifar-quick cifar-full

test:
	python -m unittest discover -v

demo:
	python demo.py --index 25
	python demo.py --index 187

digits:
	python experiment.py

cifar-quick:
	python cifar_experiment.py --quick --output cifar_results

cifar-full:
	python cifar_experiment.py --output cifar_results_full
