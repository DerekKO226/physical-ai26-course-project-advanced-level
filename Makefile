.PHONY: test site

test:
	bash -c 'source scripts/gen_env.sh && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests'

# Assemble the GitHub Pages site in _site/: the page in site/ and the report figures.
site:
	rm -rf _site && mkdir -p _site && cp -R site/. _site/ && cp -R report/figures _site/figures
