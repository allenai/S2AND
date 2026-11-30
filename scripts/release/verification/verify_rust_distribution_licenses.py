"""Verify that Rust wheels and source distributions retain their license notices."""

if __package__:
    from .verify_production_model_distributions import main
else:
    from verify_production_model_distributions import main

if __name__ == "__main__":
    main(description=__doc__, licenses_only=True)
