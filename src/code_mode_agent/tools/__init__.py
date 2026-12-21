import importlib
import pkgutil


def discover_tools():
    for module in pkgutil.iter_modules(__path__):
        if module.name == "registry":
            continue

        importlib.import_module(
            f".{module.name}",
            package=__name__
        )


discover_tools()