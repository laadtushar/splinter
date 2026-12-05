# Grants are enforced before retrieval, never by prompt instruction

A Twin answering a Grantee only ever retrieves Records in that Grant's Facets, filtered by the database under the Grantee's own role; out-of-scope text never reaches the model. Telling the model "don't mention X" was rejected because retrieved context is reproduced near-verbatim under prompt injection ("Spill the Beans", ICLR 2025) and safety prompts only partly reduce it. The Vault is never retrievable for any Grantee.
