from collections.abc import Sequence

import pyarrow as pa

from lenskit.data.matrix import SparseRowArray
from lenskit.parallel import AccelTask

def compute_similarities(
    ui_ratings: SparseRowArray,
    iu_ratings: SparseRowArray,
    shape: tuple[int, int],
    min_sim: float,
    save_nbrs: int | None,
) -> AccelTask[Sequence[SparseRowArray]]: ...
def score_explicit(
    sims: SparseRowArray,
    ref_items: pa.Int32Array,
    ref_rates: pa.FloatArray,
    tgt_items: pa.Int32Array,
    max_nbrs: int,
    min_nbrs: int,
) -> tuple[pa.FloatArray, pa.Int32Array]: ...
def score_implicit(
    sims: SparseRowArray,
    ref_items: pa.Int32Array,
    tgt_items: pa.Int32Array,
    max_nbrs: int,
    min_nbrs: int,
) -> tuple[pa.FloatArray, pa.Int32Array]: ...
def train_slim(
    ui_matrix: SparseRowArray,
    iu_matrix: SparseRowArray,
    l1_reg: float,
    l2_reg: float,
    max_iters: int,
    max_nbrs: int | None,
) -> AccelTask[Sequence[SparseRowArray]]: ...
def user_score_items_explicit(
    tgt_items: pa.Int32Array,
    nbr_rows: pa.Int32Array,
    nbr_sims: pa.FloatArray,
    ratings: SparseRowArray,
    max_nbrs: int,
    min_nbrs: int,
) -> pa.FloatArray: ...
def user_score_items_implicit(
    tgt_items: pa.Int32Array,
    nbr_rows: pa.Int32Array,
    nbr_sims: pa.FloatArray,
    ratings: SparseRowArray,
    max_nbrs: int,
    min_nbrs: int,
) -> pa.FloatArray: ...
