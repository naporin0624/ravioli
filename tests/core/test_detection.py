import numpy as np
import pytest
import torch

from ravioli.core.detection import combine_person_masks, dilate_mask, resolve_seg_device


class TestCombinePersonMasks:
    def test_union_of_instances(self) -> None:
        masks = np.zeros((2, 4, 4), dtype=np.float32)
        masks[0, 0:2, 0:2] = 1.0
        masks[1, 2:4, 2:4] = 1.0
        out = combine_person_masks(masks, out_size=(4, 4))
        assert out.dtype == np.uint8
        assert int(out[0, 0]) == 255 and int(out[3, 3]) == 255
        assert int(out[0, 3]) == 0

    def test_resizes_to_out_size(self) -> None:
        masks = np.ones((1, 4, 4), dtype=np.float32)
        assert combine_person_masks(masks, out_size=(8, 6)).shape == (6, 8)

    def test_no_instances_gives_empty_mask(self) -> None:
        masks = np.zeros((0, 4, 4), dtype=np.float32)
        assert int(combine_person_masks(masks, out_size=(4, 4)).sum()) == 0

    def test_thin_structure_survives_downsample(self) -> None:
        # 2px 幅の縦線を nearest-neighbor のサンプリング格子から外れた列(3-4)に置く。
        # out_size=(8, 8) への 64->8 (x8) 縮小で INTER_NEAREST は列 0, 8, 16, ... を
        # サンプリングするため列 3-4 の線を一切拾わず消える。「隠しすぎる」方向に倒すには
        # 縮小後セルの部分的被覆でもマスクする必要がある。
        masks = np.zeros((1, 64, 64), dtype=np.float32)
        masks[0, :, 3:5] = 1.0
        out = combine_person_masks(masks, out_size=(8, 8))
        assert int(out[:, 0].sum()) > 0


class TestResolveSegDevice:
    def test_returns_mps_when_available(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
        assert resolve_seg_device() == "mps"

    def test_returns_cpu_when_mps_unavailable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
        assert resolve_seg_device() == "cpu"


class TestDilateMask:
    def test_zero_radius_is_passthrough(self) -> None:
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[4:6, 4:6] = 255
        np.testing.assert_array_equal(dilate_mask(mask, 0), mask)

    def test_dilation_grows_area(self) -> None:
        mask = np.zeros((20, 20), dtype=np.uint8)
        mask[8:12, 8:12] = 255
        grown = dilate_mask(mask, 2)
        assert int((grown > 0).sum()) > int((mask > 0).sum())
        # 元の領域は必ず包含される(隠し漏れ方向に縮まない)
        assert bool((grown[mask > 0] == 255).all())

    def test_dilation_stays_binary(self) -> None:
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[5, 5] = 255
        grown = dilate_mask(mask, 1)
        assert set(np.unique(grown).tolist()) <= {0, 255}
