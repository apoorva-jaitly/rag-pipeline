# Authentication Guide

## Single Sign-On (SSO)

The platform supports SAML 2.0 single sign-on with any compliant identity
provider, including Okta, Azure AD, and Google Workspace. SSO is configured
per organization under Settings, then Security, then SAML Configuration.

SAML assertions expire after five minutes by default. If users see the error
"assertion expired", check for clock drift between the identity provider and
the service provider. A drift larger than 60 seconds will cause intermittent
login failures that are notoriously hard to reproduce.

## Password Resets

Password resets are only available for accounts that are not SSO-enforced.
A reset link is emailed after the user verifies ownership of their email
address. Reset links are valid for 30 minutes and can be used exactly once.

## API Keys

API keys are created under Settings, then API Tokens. Keys are shown once at
creation time and are stored hashed. To rotate an API key, create a new key,
deploy it to all consumers, verify traffic has moved by checking the key
usage dashboard, and only then revoke the old key. Never revoke first.
