# List the recipes.
default:
    @just --list

# Everything CI checks, except semver-checks, which compares with the release on crates.io.
check: lint test examples book
    cargo fmt --all --check
    cargo +1.88 check --all-features --locked
    RUSTDOCFLAGS="--cfg docsrs -D warnings" cargo +nightly doc --no-deps --all-features --locked
    cargo publish --dry-run --locked --allow-dirty
    cargo deny --locked check
    zizmor .github/workflows

# Format the code.
fmt:
    cargo fmt --all

# Lint and type-check.
lint:
    cargo clippy --all-targets --all-features --locked -- -D warnings

# Run every test, doc tests included.
test:
    cargo nextest run --all-features --locked
    cargo test --doc --all-features --locked

# Run every example: each checks what the book says about it.
examples:
    for example in examples/*.rs; do cargo run --quiet --all-features --locked --example "$(basename "$example" .rs)" > /dev/null; done

# Build the book into docs/book. `mdbook serve docs --open` previews it as you edit.
book:
    mdbook build docs
