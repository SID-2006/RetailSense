
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data" / "features" / "customer_rfm_scaled.csv"

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "model_metrics"

SEGMENT_OUTPUT = PROJECT_ROOT / "data" / "features" / "customer_segments.csv"


def load_features():
    """Load standardized customer RFM features."""

    rfm = pd.read_csv(INPUT_FILE)

    features = rfm[["recency", "frequency", "monetary"]]

    print(f"Customer profiles loaded: {len(rfm):,}")
    print(f"Features used for clustering: {list(features.columns)}")

    return rfm, features



def find_optimal_clusters(features):
    """Evaluate different cluster counts using the Elbow Method."""

    inertia_values = []
    cluster_range = range(2, 11)

    for k in cluster_range:
        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        model.fit(features)

        inertia_values.append(model.inertia_)

        print(f"Clusters: {k} | Inertia: {model.inertia_:.2f}")

    plt.figure(figsize=(10, 6))

    plt.plot(
        list(cluster_range),
        inertia_values,
        marker="o"
    )

    plt.title("K-Means Elbow Method")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Inertia")
    plt.xticks(list(cluster_range))
    plt.grid(alpha=0.3)

    plt.tight_layout()

    output_file = OUTPUT_DIR / "elbow_method.png"
    plt.savefig(output_file, dpi=300)
    plt.close()

    print(f"\nElbow chart saved to: {output_file}")



def evaluate_silhouette(features):
    """Evaluate clustering quality using Silhouette Score."""

    cluster_range = range(2, 11)

    for k in cluster_range:
        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(features)

        score = silhouette_score(
            features,
            labels,
            sample_size=2000,
            random_state=42
        )

        print(f"Clusters: {k} | Silhouette Score: {score:.4f}")




def compare_candidate_clusters(rfm, features):
    """Compare K=2 and K=4 using original business metrics."""

    original_file = (
        PROJECT_ROOT / "data" / "features" / "customer_rfm.csv"
    )

    original_rfm = pd.read_csv(original_file)

    for k in [2, 4]:
        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(features)

        assignments = rfm[["customer_id"]].copy()
        assignments["cluster"] = labels

        comparison = original_rfm.merge(
            assignments,
            on="customer_id",
            validate="one_to_one"
        )

        profile = comparison.groupby("cluster").agg(
            customers=("customer_id", "count"),
            avg_recency=("recency", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
            median_recency=("recency", "median"),
            median_frequency=("frequency", "median"),
            median_monetary=("monetary", "median")
        ).round(2)

        print(f"\n{'=' * 55}")
        print(f"CUSTOMER PROFILES FOR K = {k}")
        print("=" * 55)

        print(profile.to_string())


def create_final_segments(rfm, features):
    model = KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(features)

    segment_names = {
        0: "Recent Low-Frequency Customers",
        1: "High-Value Loyal Customers",
        2: "At-Risk Customers",
        3: "Dormant Customers"
    }

    segments = rfm[["customer_id"]].copy()
    segments["cluster"] = labels
    segments["segment"] = segments["cluster"].map(segment_names)

    original_file = PROJECT_ROOT / "data" / "features" / "customer_rfm.csv"
    original_rfm = pd.read_csv(original_file)

    final_data = original_rfm.merge(
        segments,
        on="customer_id",
        validate="one_to_one"
    )

    final_data.to_csv(SEGMENT_OUTPUT, index=False)

    print("\nFinal customer segments saved!")
    print(f"Output: {SEGMENT_OUTPUT}")
    print("\nSegment distribution:")
    print(final_data["segment"].value_counts().to_string())


def main():
    """Run customer segmentation model evaluation."""

    print("=" * 60)
    print("RETAILSENSE - CUSTOMER SEGMENTATION")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rfm, features = load_features()

    print("\n1. ELBOW METHOD")
    find_optimal_clusters(features)

    print("\n2. SILHOUETTE SCORE")
    evaluate_silhouette(features)

    print("\n3. COMPARING K=2 AND K=4")
    compare_candidate_clusters(rfm, features)

    print("\n4. CREATING FINAL CUSTOMER SEGMENTS")
    create_final_segments(rfm, features)

    print("\nCluster evaluation completed.")


if __name__ == "__main__":
    main()


