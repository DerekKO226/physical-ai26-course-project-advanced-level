.PHONY: test

test:
	bash -c 'source scripts/gen_env.sh && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests'
