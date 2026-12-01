# Repository transfer

A maintainer transfers the existing repository using **Settings → General →
Danger Zone → Transfer ownership**, specifying the destination organisation
and new repository name together. This operation preserves repository identity,
commit history, issues, pull requests, stars, forks, tags and releases. Keep the
old path vacant permanently so Git and web redirects continue to work.
[GitHub transfer requirements](https://docs.github.com/en/repositories/creating-and-managing-repositories/transferring-a-repository)

1. Record the source repository ID, branch tips, tag names and object IDs,
   GitHub release IDs, open issues and PRs, issue assignees and fork network.
   Record existing protections, required checks, environments, App installations,
   hooks, deploy keys, runner groups, variables and secret **names** privately.
   GitHub may clear issue assignees outside the destination organisation.
2. Check both names with `gh api repos/OWNER/NAME --jq '{id,full_name,fork}'`.
   A different destination ID means an existing repository occupies the name.
   Obtain owner approval for a separate, non-destructive rename of that
   repository to an agreed available name. Confirm that the organisation has no
   fork in the source network and that the operator can create repositories in
   the organisation. An empty default branch still reserves a name.
3. Open the reviewed migration branch against the source repository and obtain
   a passing CI run. Leave the PR open. Obtain explicit approval for transfer.
   Transfer the source repository to `aaif-goose/oi-kit-inference`. Check the
   destination ID against the recorded source ID before updating any remotes,
   publisher configuration or package metadata outside this repository.
4. Verify the source URL redirects to the transferred repository and compare
   the recorded Git and GitHub objects. Update each checkout with
   `git remote set-url origin https://github.com/aaif-goose/oi-kit-inference.git`.
   Update reusable workflow and action references directly. Calls to actions
   hosted at renamed paths can fail. Check Pages/custom domains separately
   if enabled. [GitHub rename behavior](https://docs.github.com/en/repositories/creating-and-managing-repositories/renaming-a-repository)
5. Verify the destination controls below. Dispatch **CI** and **Native release
   gate** at the migration branch tip with the full matrix. Enable both GPU
   inputs once trusted runners are available. Record the workflow URLs, tested
   SHA and GPU jobs that actually ran. Merge only after the destination checks
   pass. Use the resulting reviewed release commit for the
   [publication procedure](releasing.md).

## Destination controls

| Area | Verification |
| --- | --- |
| Access and project governance | Assign the approved maintainer and recovery teams. Confirm inherited repository and organisation rules, including branch protection, required reviews/checks, DCO or CLA Apps, and required signatures. Check effective CODEOWNERS and security reporting instructions with the project maintainers. Goose has its own CODEOWNERS and contribution process. [Goose contribution guide](https://github.com/aaif-goose/goose/blob/main/CONTRIBUTING.md) |
| Actions | Check allowed actions, token defaults, fork approval policy and effective restrictions on PR creation. Confirm release App installation and environment approvals in the destination. Check repository and organisation secret/variable scopes. Verify OIDC trust names the transferred repository, exact publishing workflow and environment. |
| Runners | Confirm access to the named GitHub-hosted macOS, Ubuntu and Windows images. Check runner groups for trusted self-hosted Linux x64 CUDA and Windows X64 CUDA jobs. A skipped GPU job supplies no hardware validation. |
| GHCR | Give the transferred repository access to publish the CUDA validation image under the new organisation package. Verify image tags and digests before pointing consumers at them. GitHub Packages linkage depends on the registry. |
| Integrations | Compare installed GitHub Apps, webhooks, deploy keys, external action references and documentation hosts. Exercise the private security-reporting path approved by the organisation. Confirm team access to recovery channels and ownership of release infrastructure. |
