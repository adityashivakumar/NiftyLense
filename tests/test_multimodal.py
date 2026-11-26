import numpy as np
import pytest

from src.models.multimodal import late_fusion_predictions


def test_late_fusion_blends_price_and_text_on_same_window():
    result = late_fusion_predictions([0.1, 0.3], [0.5, 0.1], price_weight=0.75)
    np.testing.assert_allclose(result, [0.2, 0.25])


@pytest.mark.parametrize(
    "price,text,weight",
    [([], [], 0.5), ([1], [1, 2], 0.5), ([1], [1], 1.1), ([np.nan], [1], 0.5)],
)
def test_late_fusion_rejects_invalid_inputs(price, text, weight):
    with pytest.raises(ValueError):
        late_fusion_predictions(price, text, weight)
