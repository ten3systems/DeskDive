import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("free_input", Path(__file__).parents[1] / "scripts/free-input.py")
free_input = importlib.util.module_from_spec(spec)
spec.loader.exec_module(free_input)

KEYMAP = """xkb_keymap {
xkb_types "complete" { };
xkb_compatibility "complete" {
    interpret.repeat= False;
    interpret ISO_Level2_Latch+Exactly(Shift) {
        action= LatchMods(modifiers=Shift);
    };
};
};
"""


def test_only_adds_the_ungrab_action():
    changed = free_input.with_ungrab(KEYMAP)
    assert changed.replace(free_input.UNGRAB, "") == KEYMAP
    assert changed.index("XF86Ungrab") < changed.index("ISO_Level2_Latch")
