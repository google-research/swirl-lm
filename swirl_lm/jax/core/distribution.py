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
"""Joins a multi-process JAX cluster, so a run can span more than one node.

JAX is multi-controller: every node runs this same program, and
`jax.distributed.initialize` is how those peers rendezvous and agree on one
global device list rather than each process seeing only its own GPUs which
would run two independent simulations.

Platform note: the launcher detection below is specific to HPC clusters whose
jobs are started by Slurm (`srun`), Open MPI or a PMI-based `mpirun`, for
example NERSC Perlmutter. On any other platform none of these variables is set
and `initialize()` is a no-op.

Encapsulated here because it is a process-global, once-only side effect that
has to precede every call touching the XLA backend (`jax.devices` and
`jax.device_count` included). Call `initialize()` as the first statement of
`main()`.

The read-side counterpart is `global_layout.to_host_array`, which gathers a
state array that spans processes.
"""

import os

from absl import logging
import jax


# Launcher variables carrying the process count. JAX detects the launchers
# themselves. If any of these variables is set, `jax.distributed.initialize()`
# needs to run. Else the environment is outside a cluster and/or a single-
# process run. All of them are platform-specific: they exist only under the
# HPC launcher named next to each.
_PROCESS_COUNT_VARS = (
    # Slurm (`srun` / `sbatch`).
    'SLURM_NTASKS',
    'SLURM_NPROCS',
    # Open MPI (`mpirun`).
    'OMPI_COMM_WORLD_SIZE',
    # PMI-based launchers (e.g. MPICH's Hydra).
    'PMI_SIZE',
)

# Forces multi-process on ('1') or off ('0'), bypassing detection. A hung
# start is ambiguous between the rendezvous and the job itself, and setting
# this to 0 separates the two. The `multiprocess` argument of `initialize`
# takes precedence over this variable.
_OVERRIDE_VAR = 'SWIRL_LM_MULTIPROCESS'


def _local_device_ids() -> list[int] | None:
  """Devices this process claims, or None to leave the choice to JAX.

  Slurm-specific: every variable read here is set by Slurm only, so on any
  other platform this returns None.

  JAX pins a detected Slurm task to `[SLURM_LOCALID]`, which idles every GPU
  but one when a node runs a single task. Claiming the node's full list
  instead keeps each node's collectives inside one process, so that only the
  hop between nodes crosses a process boundary.

  Read from the environment, since any call that would enumerate devices
  initializes the backend and so cannot precede `initialize`.

  Returns:
    A list of device ids, or None to leave the choice to JAX.
  """
  # Slurm-only variables: a missing one means this is not a Slurm job.
  try:
    tasks = int(os.environ['SLURM_NTASKS'])
    nodes = int(os.environ['SLURM_NNODES'])
    gpus = int(os.environ['SLURM_GPUS_ON_NODE'])
  except (KeyError, ValueError):
    return None
  # One task per node, and more than one device for it to hold.
  if nodes < 1 or tasks != nodes or gpus < 2:
    return None
  return list(range(gpus))


def launcher_process_count() -> int:
  """Returns the process count this job was launched with, 1 if unlaunched.

  Read from the environment rather than from `jax.process_count`, which is
  only correct after `initialize` and which initializes the backend.
  """
  for var in _PROCESS_COUNT_VARS:
    value = os.environ.get(var)
    if value:
      try:
        return int(value)
      except ValueError:
        logging.warning('%s is set to %r, which is not a count.', var, value)
  return 1


def initialize(multiprocess: bool | None = None) -> None:
  """Joins the cluster, if this process was launched as part of one.

  Idempotent, and a no-op outside a multi-process launch, so entry points can
  call it unconditionally.

  Args:
    multiprocess: True joins a cluster and False stays single-process, both
      regardless of the environment. None, the default, decides from the
      environment: the `SWIRL_LM_MULTIPROCESS` override if it is set to 0 or
      1, else the launcher's process count.

  Raises:
    RuntimeError: If the cluster cannot be joined.
  """
  if jax.distributed.is_initialized():
    return

  if multiprocess is None:
    override = os.environ.get(_OVERRIDE_VAR)
    if override in ('0', '1'):
      logging.info('%s=%s overrides the launcher.', _OVERRIDE_VAR, override)
      multiprocess = override == '1'
    else:
      multiprocess = launcher_process_count() > 1
  if not multiprocess:
    return

  # The coordinator address, the process count and this process's id are all
  # derived from the launcher's environment. On Slurm the address is the first
  # host of `SLURM_STEP_NODELIST` with a port taken from the job id, and
  # `local_device_ids` defaults to `[SLURM_LOCALID]`, which is why one task per
  # GPU needs no `CUDA_VISIBLE_DEVICES`.
  local_device_ids = _local_device_ids()
  if local_device_ids is not None:
    logging.info(
        'One task per node: claiming local devices %s rather than the one '
        'SLURM_LOCALID names.',
        local_device_ids,
    )
  try:
    jax.distributed.initialize(local_device_ids=local_device_ids)
  except (ValueError, RuntimeError) as e:
    raise RuntimeError(
        'Could not join a multi-process JAX cluster. Either the environment '
        'announces several processes although this one was not started '
        'through the launcher (for example `python` rather than '
        '`srun python` inside a Slurm allocation), or JAX does not detect '
        f'this launcher. Pass `multiprocess=False` or set {_OVERRIDE_VAR}=0 '
        'to run single-process.'
    ) from e

  logging.info(
      'Joined cluster as process %d of %d, holding %d of %d %s devices.',
      jax.process_index(),
      jax.process_count(),
      jax.local_device_count(),
      jax.device_count(),
      jax.default_backend(),
  )
