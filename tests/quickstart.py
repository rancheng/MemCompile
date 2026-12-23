"""Run with an empty home from outside the checkout."""
import hashlib
import sys
from importlib.metadata import distribution
from pathlib import Path

import memcompile
from memcompile import Memory

assert Path(memcompile.__file__).is_relative_to(sys.prefix)
assert memcompile.__version__ == distribution("memcompile").version == "0.2.0.dev0"
for requirement in distribution("memcompile").requires or ():
    assert requirement.endswith('extra == "local"'), requirement
with Memory() as m:
    tid = m.add("Project Linden moved to Bergen.", key="move-1")
with Memory() as m:
    q = "Where did Project Linden move?"
    packet = m.context(q, 512)
    assert packet.ids == (tid,) and packet.input_tokens <= 512
    assert "Project Linden moved to Bergen." in packet.text
    result = m.ask(q)
    assert result.text == "Project Linden moved to Bergen." and result.peak_reserved <= 4096
    assert result.context == packet and result.finish_reason == "extractive"
    assert result.profile == m.profile == "bare-lexical"
    assert result.config_hash == m.config_hash == hashlib.sha256(m.manifest.encode()).hexdigest()
    print(m.profile, m.config_hash, result.text)
