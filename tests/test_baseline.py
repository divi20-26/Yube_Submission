import numpy as np
import pandas as pd

from yubi_val.models.baseline import MatrixPricingBaseline


def test_matrix_pricing_uses_progressively_broader_medians_and_global_fallback():
    training = pd.DataFrame(
        [
            {"rating": "A", "sector": "Utility", "maturity_years": 3.0, "spread_bps": 100.0},
            {"rating": "A", "sector": "Utility", "maturity_years": 4.0, "spread_bps": 200.0},
            {"rating": "A", "sector": "Financial", "maturity_years": 3.0, "spread_bps": 300.0},
            {"rating": "B", "sector": "Industrial", "maturity_years": 8.0, "spread_bps": 500.0},
        ]
    )
    queries = pd.DataFrame(
        [
            {"rating": "A", "sector": "Utility", "maturity_years": 3.0},
            {"rating": "A", "sector": "Utility", "maturity_years": 8.0},
            {"rating": "A", "sector": "Government", "maturity_years": 8.0},
            {"rating": "C", "sector": "Government", "maturity_years": 8.0},
        ],
        index=[4, 4, 7, 7],
    )

    predictions = MatrixPricingBaseline().fit(training).predict(queries)

    np.testing.assert_allclose(predictions, [100.0, 150.0, 200.0, 250.0])
