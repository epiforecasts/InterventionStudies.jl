# Changelog fragments

A pull request records its changelog entry as a file in this directory. It does not edit `CHANGELOG.md`. Two pull requests then never touch the same lines and cannot conflict, and a merge cannot bring back an entry that a release removed.

## Adding an entry

Create `changelog.d/<category>-<slug>.md`, where `<category>` is one of the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) headings in lower case:

    added  changed  deprecated  removed  fixed  security

Any slug that does not collide with another open pull request will do. The file holds the text of the entry, without the leading `- `:

```markdown
`CoxHazardRatio` takes a `GammaFrailty` as well as a `LogNormalFrailty`.
```

Several paragraphs and nested bullets are fine. Write the text flush left: it is indented under its bullet when assembled.

Every file in this directory is read as an entry. A file that cannot be read fails CI: a name without one of the categories above, a subdirectory or an empty file. The script ignores names beginning with a dot and the leftovers of an editor or a merge: `#...#`, `...~`, `.bak`, `.swp`, `.swo`, `.orig`, `.rej`, and the `.BACKUP.1234.` copies from `git mergetool`.

## No entry to record

CI fails a pull request that adds no fragment. A change that needs none takes the `no changelog` label. That covers a change to CI or tests alone, and the release pull request, which deletes the fragments. The label excuses only the missing entry: any fragment the pull request touches must still be readable.

## Reading them

    julia scripts/changelog.jl          # what the next release's section will say
    julia scripts/changelog.jl 0.1.0    # fold the fragments into CHANGELOG.md

The second form writes a new version section at the `<!-- releases go below this line -->` marker in `CHANGELOG.md` and deletes the fragments. It looks for nothing but the marker:

- Everything below the marker ends up in the new release: the fragments and any entry written there by hand.
- Text above the marker stays under `## [Unreleased]`. That is right for prose about the unreleased state. An entry written there is left behind after the release, and the script warns about it.

Run this on the release branch and read the result before committing. Hand-written entries give a release a second set of `### Added`, `### Changed` and `### Fixed` headings, which need merging by hand.
