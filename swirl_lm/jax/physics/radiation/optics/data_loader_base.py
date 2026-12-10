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

# Copyright 2023 Google LLC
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
"""A base loader class for the RRTMGP lookup tables (JAX).

JAX port of `swirl_lm.physics.radiation.optics.data_loader_base`.
"""


import abc
import dataclasses
import os
import stat
import tempfile
from typing import ClassVar
import uuid

from etils import epath
import jax
import jax.numpy as jnp
import netCDF4 as nc
import numpy as np

# Type aliases for tensor and dimension maps.
TensorMap = dict[str, jax.Array]
DimensionMap = dict[str, int]


@dataclasses.dataclass(frozen=True)
class DataLoaderBase(metaclass=abc.ABCMeta):
  """Generic data loader that reads a .nc file and constructs JAX arrays."""

  _NETCDF_DATA_DIR: ClassVar[str | None] = None

  @classmethod
  def _create_index(cls, name_arr: list[str]) -> dict[str, int]:
    """Utility function for generating an index from a sequence of names."""
    return {name: idx for idx, name in enumerate(name_arr)}

  @classmethod
  def _get_cache_dir(cls) -> str:
    """Returns a private per-user cache directory, verifying ownership."""
    if cls._NETCDF_DATA_DIR is not None:
      cache_dir = cls._NETCDF_DATA_DIR
    else:
      uid = os.getuid() if hasattr(os, 'getuid') else 'user'
      cache_dir = os.path.join(tempfile.gettempdir(), f'swirl_lm_netcdf_{uid}')
    if os.path.islink(cache_dir):
      raise ValueError(
          f'NetCDF cache path {cache_dir} must not be a symlink.'
      )
    # `exist_ok`: with several processes on one node the loser of the race
    # arrives after the winner has created the directory.
    os.makedirs(cache_dir, mode=0o700, exist_ok=True)
    st = os.lstat(cache_dir)
    if not stat.S_ISDIR(st.st_mode):
      raise ValueError(
          f'NetCDF cache path {cache_dir} is not a real directory.'
      )
    if hasattr(os, 'getuid') and st.st_uid != os.getuid():
      raise PermissionError(
          f'NetCDF cache directory {cache_dir} is not owned by the current '
          'user.'
      )
    if stat.S_IMODE(st.st_mode) & 0o077:
      os.chmod(cache_dir, 0o700)
    return cache_dir

  @classmethod
  def _create_local_file(cls, cns_file_path: str) -> str:
    """Copies remote files locally so they can be ingested by netCDF reader."""
    cache_dir = cls._get_cache_dir()
    basename = os.path.basename(cns_file_path)
    if not basename or basename in ('.', '..'):
      raise ValueError(f'Invalid remote file path: {cns_file_path!r}')
    local_filename = os.path.join(cache_dir, basename)
    try:
      local_st = os.lstat(local_filename)
    except FileNotFoundError:
      local_st = None
    if local_st is not None:
      if not stat.S_ISREG(local_st.st_mode):
        raise ValueError(
            f'{local_filename} exists but is not a regular file.'
        )
      if hasattr(os, 'getuid') and local_st.st_uid != os.getuid():
        raise PermissionError(
            f'{local_filename} is not owned by the current user.'
        )
      return local_filename
    # Copy the file from the remote location. Processes on one node race here
    # too, so each copies to a name of its own and renames it into place. The
    # rename is atomic: no reader sees a partial file, and when two processes
    # both copy, the later rename replaces the file with identical content.
    tmp_filename = f'{local_filename}.{uuid.uuid4().hex}.tmp'
    try:
      epath.Path(cns_file_path).copy(tmp_filename)
      os.replace(tmp_filename, local_filename)
    except Exception:
      try:
        os.unlink(tmp_filename)
      except OSError:
        pass
      raise
    return local_filename

  @classmethod
  def _parse_nc_file(
      cls,
      path: str,
  ) -> tuple[nc.Dataset, TensorMap, DimensionMap]:
    """Utility function for unpacking the RRTMGP files and loading tensors.

    Args:
      path: Full path of the netCDF dataset file.

    Returns:
      A 3-tuple of 1) the original netCDF Dataset, 2) a dictionary containing
      the data as JAX arrays, and 3) a dictionary of dimensions.
    """
    local_path = cls._create_local_file(path)
    ds = nc.Dataset(local_path, 'r')

    tensor_dict: TensorMap = {}
    dim_map: DimensionMap = {k: v.size for k, v in ds.dimensions.items()}

    for key in ds.variables:
      val = ds[key][:].data
      if not np.issubdtype(val.dtype, np.number):
        continue
      if val.dtype == np.float64:
        val = val.astype(np.float32)
      tensor_dict[key] = jnp.array(val)
    return (ds, tensor_dict, dim_map)

  @classmethod
  @abc.abstractmethod
  def from_nc_file(
      cls,
      path: str,
      **kwargs,
  ) -> 'DataLoaderBase':
    """Loads lookup tables from NetCDF files and populates the attributes."""
