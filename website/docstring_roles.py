"""Extension of Griffe, that reads the docstrings: the roles of Sphinx, e.g. ``:class:`Parameter```, become code."""
import re
from typing import Any

from griffe import Extension, Object

_ROLE = re.compile(r":(?:attr|class|data|func|meth|mod):`(~?)([^`]+)`")


def replace_roles(text: str) -> str:
    """Return the text with the names in the roles as code. With ``~`` only the last part of the name is left."""
    return _ROLE.sub(lambda match: f"`{match[2].rpartition('.')[2] if match[1] else match[2]}`", text)


class DocstringRoles(Extension):
    def on_object(self, *, obj: Object, **kwargs: Any) -> None:
        if obj.docstring is not None:
            obj.docstring.value = replace_roles(obj.docstring.value)
