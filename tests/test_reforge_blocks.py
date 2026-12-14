"""The block mappings the extension brings to reForge are Forge Neo's: one trained block per model block, in order."""

import ast
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FORGE_NEO = r"\\desktop-casa\I\sd-webui-forge-neo\backend\nn\anima.py"


def table(path):
    for node in ast.walk(ast.parse(open(path, encoding="utf-8").read())):
        target = getattr(node, "target", None) or (node.targets[0] if isinstance(node, ast.Assign) else None)
        if isinstance(target, ast.Name) and target.id == "BLOCK_MAPPINGS":
            return ast.literal_eval(node.value)
    raise AssertionError(f"no BLOCK_MAPPINGS in {path}")


class BlockMappings(unittest.TestCase):
    def test_shape(self):
        for (trained, blocks), mapping in table(os.path.join(ROOT, "lib_anima_ref", "reforge.py")).items():
            self.assertEqual(len(mapping), blocks)
            self.assertEqual((mapping[0], mapping[-1]), (0, trained - 1))
            self.assertEqual(mapping, sorted(mapping))
            self.assertEqual(set(mapping), set(range(trained)))

    @unittest.skipUnless(os.path.exists(FORGE_NEO), "Forge Neo's source is not reachable")
    def test_same_as_forge_neo(self):
        self.assertEqual(table(os.path.join(ROOT, "lib_anima_ref", "reforge.py")), table(FORGE_NEO))


if __name__ == "__main__":
    unittest.main()
