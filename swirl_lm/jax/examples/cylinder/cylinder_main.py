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
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Runs the cylinder validation case.

Unlike the other examples the config file holds a `CylinderCase`, not a
`SwirlLMParameters`; the solver configuration is derived from it so the
Reynolds number and the viscosity cannot disagree. `--dump_config` writes the
derived configuration out so a run can record exactly what it solved.

The resolution, the decomposition, the Poisson solver and its iteration count
are all read from the config file. `--reynolds_number` is the one case parameter
kept as a flag, because the viscosity follows from it.
"""

import os

from absl import app
from absl import flags
from absl import logging
from google.protobuf import text_format
import jax
import numpy as np

from swirl_lm.jax.core import distribution
from swirl_lm.jax.core import driver as driver_lib
from swirl_lm.jax.examples.cylinder import cylinder
from swirl_lm.jax.examples.cylinder import cylinder_pb2

jax.config.update('jax_enable_x64', False)

_NUM_CYCLES = flags.DEFINE_integer(
    'num_cycles',
    1,
    'number of cycles to run. Each cycle generates a set of output',
)
_NUM_STEPS = flags.DEFINE_integer(
    'num_steps', 1, 'number of steps to run before generating an output.'
)
_CONFIG_FILEPATH = flags.DEFINE_string(
    'config_filepath',
    None,
    'The full path to a CylinderCase config file.',
    allow_override=True,
)
_CHECKPOINT_DIR = flags.DEFINE_string(
    'checkpoint_dir',
    None,
    'The full path to a checkpoint directory.',
    allow_override=True,
)
_CHECKPOINT_INTERVAL = flags.DEFINE_integer(
    'checkpoint_interval',
    10,
    'interval at which to write solution.',
)
_REYNOLDS_NUMBER = flags.DEFINE_float(
    'reynolds_number',
    None,
    'Overrides the Reynolds number in the config. The viscosity follows.',
)
_DUMP_CONFIG = flags.DEFINE_bool(
    'dump_config',
    True,
    'Write the derived solver configuration next to the checkpoints.',
)

_LOG_POISSON_RESIDUAL = flags.DEFINE_bool(
    'log_poisson_residual',
    False,
    'Report the pressure solve relative residual and the continuity ratio '
    'every sub-iteration. Costs one extra operator application per solve.',
)
_MULTIPROCESS = flags.DEFINE_boolean(
    'multiprocess',
    None,
    'Whether to join a multi-process JAX cluster. Unset decides from the '
    'launcher environment; --nomultiprocess forces a single-process run.',
)
_PROFILE_DIR = flags.DEFINE_string(
    'profile_dir',
    None,
    'If set, writes a profiler trace of one cycle to this directory.',
)
_PROFILE_CYCLE = flags.DEFINE_integer(
    'profile_cycle',
    1,
    'The cycle to trace when --profile_dir is set. Not cycle 0, which '
    'compiles the step function.',
)

FLAGS = flags.FLAGS


def _make_case() -> cylinder_pb2.CylinderCase:
  """Reads the case file, applying the one command-line override."""
  case = cylinder_pb2.CylinderCase()
  if FLAGS.config_filepath:
    with open(FLAGS.config_filepath, 'r') as f:
      text_format.Parse(f.read(), case)
  if _REYNOLDS_NUMBER.value is not None:
    case.reynolds_number = _REYNOLDS_NUMBER.value
  return case


def _check_device_count(case: cylinder_pb2.CylinderCase) -> None:
  """Compares the requested decomposition with the devices actually present.

  Args:
    case: The resolved case parameters.

  Raises:
    ValueError: If there are fewer devices than the decomposition needs.
  """
  wanted = case.cores_x * case.cores_y * case.cores_z
  available = jax.device_count()
  if available < wanted:
    if jax.process_count() > 1:
      # `device_count` is already the whole job here, so the shortfall is in
      # the allocation, not in anything the process could set.
      remedy = (
          f'This {jax.process_count()}-process job has '
          f'{jax.local_device_count()} device(s) per process; ask the '
          f'scheduler for {wanted} in total.'
      )
    else:
      remedy = (
          'On GPU, request more devices from the scheduler, or launch one '
          'task per device so the processes can join into one job; on CPU, '
          f'set XLA_FLAGS=--xla_force_host_platform_device_count={wanted}.'
      )
    raise ValueError(
        f'The configuration asks for {wanted} cores '
        f'({case.cores_x}x{case.cores_y}x{case.cores_z}) but JAX sees '
        f'{available} device(s) on the {jax.default_backend()} backend. '
        + remedy
    )
  if available > wanted:
    logging.warning(
        'Using %d of %d available %s device(s): the configuration asks for '
        '%dx%dx%d. The remaining %d will sit idle. Set cores_x/cores_y/'
        'cores_z in the config file so their product is %d to use them all.',
        wanted, available, jax.default_backend(),
        case.cores_x, case.cores_y, case.cores_z,
        available - wanted, available,
    )


def main(_):
  # Before anything that touches the XLA backend, `_check_device_count`
  # included -- otherwise each node would see only its own GPUs.
  distribution.initialize(multiprocess=_MULTIPROCESS.value)

  case = _make_case()
  _check_device_count(case)
  simulation = cylinder.Cylinder(case)
  params = simulation.params
  params.log_poisson_residual = _LOG_POISSON_RESIDUAL.value
  logging.info('%s', simulation.summary())

  # One writer: every process derives the identical configuration, so letting
  # them all write would have them truncating the same file concurrently.
  if _DUMP_CONFIG.value and FLAGS.checkpoint_dir and jax.process_index() == 0:
    os.makedirs(FLAGS.checkpoint_dir, exist_ok=True)
    path = os.path.join(FLAGS.checkpoint_dir, 'derived_config.pbtxt')
    with open(path, 'w') as f:
      f.write(simulation.config_text())
    logging.info('Derived solver configuration written to %s', path)

  # Sample the transverse velocity in the wake every step.
  mesh = driver_lib.create_mesh(params)
  record: list[np.ndarray] = []

  state = driver_lib.run_simulation(
      params=params,
      init_fn=simulation.initialization,
      num_steps=_NUM_CYCLES.value * _NUM_STEPS.value,
      num_steps_per_cycle=_NUM_STEPS.value,
      checkpoint_dir=FLAGS.checkpoint_dir,
      checkpoint_interval=_CHECKPOINT_INTERVAL.value,
      probe_fn=simulation.probe_fn(mesh),
      probe_sink=record.append,
      profile_dir=_PROFILE_DIR.value,
      profile_cycle=_PROFILE_CYCLE.value,
  )
  signal = np.concatenate(record) if record else np.zeros(0)

  # Below about Re = 47 the wake is steady and the bubble length is the
  # quantity to compare; above it the wake sheds and the bubble length
  # oscillates, so it is reported but should not be read as a validation.
  # The probe is `psum`-reduced inside the cycle, so every process holds the
  # same record. One of them writes it.
  if FLAGS.checkpoint_dir and signal.size and jax.process_index() == 0:
    path = os.path.join(FLAGS.checkpoint_dir, 'wake_probe.npy')
    np.save(path, signal)
    logging.info('Wake probe record (%d samples) written to %s',
                 signal.size, path)

  length = simulation.recirculation_length(state)
  steady = simulation.case.reynolds_number < 47.0
  logging.info(
      'recirculation length L/d = %.3f%s',
      length,
      '' if steady else '  (wake is shedding; not a steady-state measure)',
  )
  if steady:
    logging.info('published value at Re = 40 is about 2.2')
  else:
    # Drop the start-up transient before estimating the frequency: the wake
    # takes a few flow-through times to establish, and those samples would
    # otherwise widen the spectral peak.
    keep = signal[int(simulation.case.probe_discard * signal.size):]
    periods = keep.size * simulation.dt * 0.165 / simulation.diameter
    if periods < 8.0:
      logging.warning(
          'the probe record after discarding the transient covers only %.1f '
          'shedding periods; the frequency estimate will be coarse. Run '
          'longer, or lower `probe_discard` in the config file.',
          periods,
      )
    strouhal = simulation.strouhal_number(keep)
    logging.info(
        'Strouhal number St = %.4f from %d samples (~%.0f shedding '
        'periods); the published value at Re = 100 is 0.16 to 0.17',
        strouhal, keep.size, periods,
    )


if __name__ == '__main__':
  app.run(main)
