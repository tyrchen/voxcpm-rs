build:
	@cargo build --workspace

build-release:
	@cargo build --workspace --release

download-8bit:
	@cargo run --release --bin voxcpm -- download 8bit

download-4bit:
	@cargo run --release --bin voxcpm -- download 4bit

info:
	@cargo run --release --bin voxcpm -- info

serve:
	@cargo run --release --bin voxcpm -- serve --model 8bit

daemon-start:
	@cargo run --release --bin voxcpm -- daemon start --model 8bit

daemon-stop:
	@cargo run --release --bin voxcpm -- daemon stop

daemon-status:
	@cargo run --release --bin voxcpm -- daemon status

daemon-logs:
	@cargo run --release --bin voxcpm -- daemon logs -f

check:
	@cargo check --workspace --all-targets --all-features

fmt:
	@cargo +nightly fmt --all

lint:
	@cargo +nightly fmt --all -- --check
	@cargo clippy --workspace --all-targets --all-features -- -D warnings

test:
	@cargo nextest run --workspace --all-features
	@cargo test --workspace --all-features --doc

audit:
	@cargo audit
	@cargo deny check

ci: lint test audit

doc-backend:
	@if command -v clade >/dev/null 2>&1 && clade auth status --json 2>/dev/null | grep -q '"origin"'; then \
		echo clade; \
	elif command -v clade >/dev/null 2>&1; then \
		echo "clade is installed but not logged in: run 'clade login' (or 'clade doctor')" >&2; \
		exit 1; \
	else \
		echo local; \
	fi

check-agent-sync:
	@cmp -s CLAUDE.md AGENTS.md || { \
		echo "AGENTS.md must stay in sync with CLAUDE.md"; \
		echo "Update both files with the same shared project instructions."; \
		exit 1; \
	}
	@tmp_dir=$$(mktemp -d); \
	trap 'rm -rf "$$tmp_dir"' EXIT; \
	cp -R .claude/skills "$$tmp_dir/expected-skills"; \
	find "$$tmp_dir/expected-skills" -name SKILL.md -exec perl -0pi -e 's/CLAUDE\.md/AGENTS.md/g; s/Claude/Codex/g; s/claude/codex/g' {} +; \
	diff -ru --exclude agents "$$tmp_dir/expected-skills" .agents/skills || { \
		echo "Codex skills must stay in sync with Claude skills after Claude-to-Codex renaming."; \
		echo "Update .claude/skills first, then mirror the shared content into .agents/skills."; \
		exit 1; \
	}

VERSION := $(shell sed -n 's/^version = "\([^"]*\)"/\1/p' apps/cli/Cargo.toml | head -n 1)
RELEASE_TAG := v$(VERSION)
RELEASE_PKG := voxcpm-$(RELEASE_TAG)-aarch64-apple-darwin
SIGN_IDENTITY ?= Developer ID Application: Tian Chen (P5YL2MWHJ8)

package-macos:
	@MACOSX_DEPLOYMENT_TARGET=12.0 cargo build --release --locked --bin voxcpm
	@BIN_PATH=$$(cargo metadata --format-version=1 --no-deps | python3 -c "import json,sys,os; print(os.path.join(json.load(sys.stdin)['target_directory'], 'release', 'voxcpm'))"); \
	ACTUAL_MINOS=$$(otool -l "$$BIN_PATH" | awk '/minos/{print $$2; exit}'); \
	echo "Built binary minos=$$ACTUAL_MINOS (target <= 12.0)"; \
	rm -rf "dist/$(RELEASE_PKG)" "dist/$(RELEASE_PKG).tar.gz" "dist/$(RELEASE_PKG).tar.gz.sha256"; \
	mkdir -p "dist/$(RELEASE_PKG)"; \
	cp "$$BIN_PATH" "dist/$(RELEASE_PKG)/voxcpm"; \
	cp LICENSE.md README.md README.zh-CN.md "dist/$(RELEASE_PKG)/"; \
	chmod +x "dist/$(RELEASE_PKG)/voxcpm"; \
	if [ -n "$(SIGN_IDENTITY)" ] && security find-identity -v -p codesigning 2>/dev/null | grep -Fq "$(SIGN_IDENTITY)"; then \
		echo "Signing dist/$(RELEASE_PKG)/voxcpm with: $(SIGN_IDENTITY)"; \
		codesign --force --options runtime --timestamp --sign "$(SIGN_IDENTITY)" "dist/$(RELEASE_PKG)/voxcpm"; \
		codesign --verify --deep --strict --verbose=2 "dist/$(RELEASE_PKG)/voxcpm"; \
	fi; \
	(cd dist && COPYFILE_DISABLE=1 tar -czf "$(RELEASE_PKG).tar.gz" "$(RELEASE_PKG)" && shasum -a 256 "$(RELEASE_PKG).tar.gz" > "$(RELEASE_PKG).tar.gz.sha256"); \
	ls -lh "dist/$(RELEASE_PKG)/voxcpm" "dist/$(RELEASE_PKG).tar.gz" "dist/$(RELEASE_PKG).tar.gz.sha256"

publish-release: package-macos
	@git diff --quiet || { echo "Working tree is dirty; commit changes before publishing a release." >&2; exit 1; }
	@git rev-parse "$(RELEASE_TAG)" >/dev/null 2>&1 && { echo "Tag $(RELEASE_TAG) already exists; bump version first." >&2; exit 1; } || true
	@git tag -a "$(RELEASE_TAG)" -m "Release $(RELEASE_TAG)"
	@git push origin "$(RELEASE_TAG)"
	@gh release create "$(RELEASE_TAG)" \
		"dist/$(RELEASE_PKG).tar.gz" \
		"dist/$(RELEASE_PKG).tar.gz.sha256" \
		--title "$(RELEASE_TAG)" \
		--generate-notes
	@gh api "repos/tyrchen/voxcpm-rs/releases?per_page=10" > docs/releases.json
	@echo "Published $(RELEASE_TAG) and refreshed docs/releases.json"

release:
	@cargo release tag --execute
	@git cliff -o CHANGELOG.md
	@git commit -a -n -m "Update CHANGELOG.md" || true
	@git push origin master
	@cargo release push --execute

update-submodule:
	@git submodule update --init --recursive --remote

.PHONY: build build-release download-8bit download-4bit info serve daemon-start daemon-stop daemon-status daemon-logs check fmt lint test audit ci doc-backend check-agent-sync package-macos publish-release release update-submodule
