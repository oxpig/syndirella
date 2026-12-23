"""Sampling results must be written under the scaffold's own directory.

The sampler used to be handed ``workshop.output_dir``, the top-level ``--output``
directory, so it wrote ``<output>/surrogate_al/``. Every other part of the
pipeline writes under ``<output>/<inchikey>/`` (see ``Library.output_dir``).
With more than one scaffold in a run, the second scaffold silently overwrote the
first scaffold's ``surrogate_al_results.csv``, ``reactant_lists.json`` and
``run_summary.json``.

Nothing raised, and a single-scaffold test run looked perfectly healthy, so this
pins the call site itself.
"""

import ast
import os
import unittest


def _pipeline_source():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, '..', 'pipeline.py')
    with open(os.path.normpath(path)) as fh:
        return fh.read(), os.path.normpath(path)


def _sampling_calls(tree):
    """Every call to the single-step sampling entry point."""
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, 'id', None)
        if name == 'run_ts_rws_pipeline_for_single_step':
            found.append(node)
    return found


class TestSamplingOutputLocation(unittest.TestCase):

    def setUp(self):
        src, self.path = _pipeline_source()
        self.tree = ast.parse(src)
        self.calls = _sampling_calls(self.tree)

    def test_the_sampling_entry_point_is_called(self):
        """Guard against the call being renamed and this test quietly passing."""
        self.assertEqual(
            len(self.calls), 1,
            f'expected exactly one sampling call in {self.path}, found {len(self.calls)}')

    def test_output_dir_is_the_per_scaffold_directory(self):
        call = self.calls[0]
        kw = {k.arg: k.value for k in call.keywords}
        self.assertIn('output_dir', kw, 'sampling call passes no output_dir')

        value = kw['output_dir']
        self.assertIsInstance(
            value, ast.Attribute,
            'output_dir must be an attribute lookup, not a bare name or literal')
        self.assertEqual(
            value.attr, 'output_dir',
            f'expected <object>.output_dir, got .{value.attr}')
        self.assertIsInstance(value.value, ast.Name)
        self.assertEqual(
            value.value.id, 'final_library',
            'output_dir must come from the library (<output>/<inchikey>), not from '
            'the workshop (the top-level --output directory), or two scaffolds in '
            'one run overwrite each other')

    def test_library_output_dir_is_scaffold_scoped(self):
        """The guarantee above only holds if Library nests by scaffold id."""
        here = os.path.dirname(os.path.abspath(__file__))
        path = os.path.normpath(os.path.join(here, '..', 'route', 'Library.py'))
        with open(path) as fh:
            tree = ast.parse(fh.read())

        joins = []
        for node in ast.walk(tree):
            if isinstance(node, ast.AnnAssign):
                target, value = node.target, node.value
            elif isinstance(node, ast.Assign):
                target, value = node.targets[0], node.value
            else:
                continue
            if (isinstance(target, ast.Attribute)
                    and target.attr == 'output_dir'
                    and isinstance(value, ast.Call)):
                joins.append(ast.unparse(value))

        self.assertTrue(joins, f'no self.output_dir assignment found in {path}')
        self.assertTrue(
            any('config.id' in j and 'join' in j for j in joins),
            f'Library.output_dir no longer joins the scaffold id: {joins}')


if __name__ == '__main__':
    unittest.main()
