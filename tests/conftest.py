import textwrap

import pytest

SAMPLE_DIFF = textwrap.dedent("""\
    diff --git a/app/server.py b/app/server.py
    index 1111111..2222222 100644
    --- a/app/server.py
    +++ b/app/server.py
    @@ -1,5 +1,6 @@
     import os
    +import subprocess

     def handler(request):
    -    name = request.args["name"]
    +    name = request.args.get("name")
         return name
    @@ -20,3 +21,4 @@ def other():
         a = 1
    --- old SQL comment line
    +    b = 2
    +    c = 3
         return a
    diff --git a/app/new_mod.py b/app/new_mod.py
    new file mode 100644
    index 0000000..3333333
    --- /dev/null
    +++ b/app/new_mod.py
    @@ -0,0 +1,3 @@
    +def run(cmd):
    +    # TODO: validate input
    +    return eval(cmd)
    diff --git a/old_name.py b/new_name.py
    similarity index 90%
    rename from old_name.py
    rename to new_name.py
    index 4444444..5555555 100644
    --- a/old_name.py
    +++ b/new_name.py
    @@ -3,2 +3,2 @@ x = 1
    -y = 2
    +y = 3
     z = 4
    diff --git a/logo.png b/logo.png
    index 6666666..7777777 100644
    Binary files a/logo.png and b/logo.png differ
    diff --git a/gone.py b/gone.py
    deleted file mode 100644
    index 8888888..0000000
    --- a/gone.py
    +++ /dev/null
    @@ -1,2 +0,0 @@
    -print("bye")
    -x = 1
    """)


@pytest.fixture
def sample_diff() -> str:
    return SAMPLE_DIFF
