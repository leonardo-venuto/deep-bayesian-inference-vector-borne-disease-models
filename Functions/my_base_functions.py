import sys
import re
import importlib


def clean_import_module(module_name, module_alias, rm_key=True):
    if rm_key:
        # remove all references to the ode module
        ode_keys = [key for key in sys.modules.keys() if re.search(module_name, key)]
    else:
        ode_keys = []

    try:
        for key in ode_keys:
            sys.modules.pop(key)
        del globals()[module_alias]
    except:
        pass
    # import the module
    module = importlib.import_module(module_name)
    return module
