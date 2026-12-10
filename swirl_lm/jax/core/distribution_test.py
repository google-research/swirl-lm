# Copyright 2026 The swirl_lm Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for the multi-process cluster detection in `distribution`."""

import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from swirl_lm.jax.core import distribution

# Every variable `distribution` reads. Removed from the test environment so
# that a test only sees the ones it sets.
_DISTRIBUTION_VARS = (
    'SLURM_NTASKS',
    'SLURM_NPROCS',
    'SLURM_NNODES',
    'SLURM_GPUS_ON_NODE',
    'OMPI_COMM_WORLD_SIZE',
    'PMI_SIZE',
    'SWIRL_LM_MULTIPROCESS',
)


def _environ(**overrides: str):
  """Patches `os.environ` to hold only `overrides` of the variables above."""
  env = {k: v for k, v in os.environ.items() if k not in _DISTRIBUTION_VARS}
  env.update(overrides)
  return mock.patch.dict(os.environ, env, clear=True)


class LauncherProcessCountTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('unlaunched', {}, 1),
      ('slurm', {'SLURM_NTASKS': '8'}, 8),
      ('open_mpi', {'OMPI_COMM_WORLD_SIZE': '4'}, 4),
      ('skips_a_value_that_is_not_a_count',
       {'SLURM_NTASKS': 'x', 'PMI_SIZE': '4'}, 4),
  )
  def test_reads_the_count_from_the_launcher(self, env, expected):
    with _environ(**env):
      self.assertEqual(distribution.launcher_process_count(), expected)


class LocalDeviceIdsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('not_slurm', {}, None),
      ('zero_nodes',
       {'SLURM_NTASKS': '0', 'SLURM_NNODES': '0', 'SLURM_GPUS_ON_NODE': '4'},
       None),
      ('single_node_one_task',
       {'SLURM_NTASKS': '1', 'SLURM_NNODES': '1', 'SLURM_GPUS_ON_NODE': '4'},
       [0, 1, 2, 3]),
      ('one_task_per_node',
       {'SLURM_NTASKS': '2', 'SLURM_NNODES': '2', 'SLURM_GPUS_ON_NODE': '4'},
       [0, 1, 2, 3]),
      ('one_task_per_gpu',
       {'SLURM_NTASKS': '8', 'SLURM_NNODES': '2', 'SLURM_GPUS_ON_NODE': '4'},
       None),
      ('single_gpu_nodes',
       {'SLURM_NTASKS': '2', 'SLURM_NNODES': '2', 'SLURM_GPUS_ON_NODE': '1'},
       None),
  )
  def test_claims_the_node_only_with_one_task_per_node(self, env, expected):
    with _environ(**env):
      # pylint: disable-next=protected-access
      self.assertEqual(distribution._local_device_ids(), expected)


class InitializeTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self._join = self.enter_context(
        mock.patch.object(jax.distributed, 'initialize', autospec=True)
    )
    self.enter_context(
        mock.patch.object(
            jax.distributed, 'is_initialized', return_value=False
        )
    )

  def test_is_a_noop_when_unlaunched(self):
    with _environ():
      distribution.initialize()
    self._join.assert_not_called()

  def test_joins_when_the_launcher_announces_several_processes(self):
    with _environ(SLURM_NTASKS='2'):
      distribution.initialize()
    self._join.assert_called_once_with(local_device_ids=None)

  def test_environment_override_wins_over_the_launcher(self):
    with _environ(SLURM_NTASKS='2', SWIRL_LM_MULTIPROCESS='0'):
      distribution.initialize()
    self._join.assert_not_called()

  def test_argument_wins_over_the_environment(self):
    with _environ(SLURM_NTASKS='2', SWIRL_LM_MULTIPROCESS='1'):
      distribution.initialize(multiprocess=False)
    self._join.assert_not_called()

  def test_argument_forces_a_join_outside_a_launcher(self):
    with _environ():
      distribution.initialize(multiprocess=True)
    self._join.assert_called_once_with(local_device_ids=None)

  def test_is_a_noop_when_already_initialized(self):
    with _environ(SLURM_NTASKS='2'), mock.patch.object(
        jax.distributed, 'is_initialized', return_value=True
    ):
      distribution.initialize()
    self._join.assert_not_called()

  def test_a_failed_join_names_the_way_out(self):
    self._join.side_effect = ValueError('no coordinator')
    with _environ(SLURM_NTASKS='2'):
      with self.assertRaisesRegex(RuntimeError, 'SWIRL_LM_MULTIPROCESS=0'):
        distribution.initialize()


if __name__ == '__main__':
  absltest.main()
