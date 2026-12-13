import jax

jax.config.update("jax_platforms", "cpu")
pytest_plugins = ["pytester"]
