# Runbook: import Gmail without the mailbox leaving the Owner's computer

A Gmail export holds every mail ever received, with attachments, and is often many GB. The import needs only the Owner's own words in mail they sent. `core/src/splinter/ingestion/gmail_sent.py` takes those out on the computer that holds the export, so neither other people's mail nor mail the Owner excludes is copied anywhere. It also solves a practical problem: a cloud session reads the Owner's Drive through a connector that did not download files over 10 MB (seen 2026-12-06), and every file the tool writes is smaller.

**No longer waits for the filing** (Amendment 2l, 2026-12-31). Google's download link ends after about a week.

## 1. Download the export **[HUMAN]**

At takeout.google.com: "Deselect all", tick **Mail** only, "Export once", one file. Save it on the computer and unpack it. Do not upload it to Drive.

**Done when:** the computer holds `All mail Including Spam and Trash.mbox`.

## 2. Make the tool

It is one file and needs nothing installed besides Python 3.12 or newer:

```bash
python -m zipapp core/src -m splinter.ingestion.gmail_sent:main -o gmail_sent.pyz
```

**Done when:** `python gmail_sent.pyz --help` prints the options.

## 3. List whom the Owner wrote to **[HUMAN]**

In the folder with the mailbox:

```bash
python gmail_sent.pyz
```

It prints the Owner's own addresses (the senders of mail labelled "Sent"; an account in another language needs `--me ADDRESS`) and writes `splinter-gmail/recipients.csv`: address, names, number of messages, first and last day, and which own address was used. It copies no message text.

**Done when:** `recipients.csv` is where the import runs, and the printed addresses are all the Owner's and none is missing.

## 4. Decide who is never imported

Sort the list into the groups the Owner excludes and everything else. Show the Owner every line whose group is not plain from its name. Write the excluded domains and addresses into `gmail.txt`, one per line. A message with any recipient in it is left out whole. An own address used only for excluded work goes into `gmail.txt` too, and the others are given with `--me`.

**Done when:** the Owner has seen every unclear line, and `gmail.txt` is on the computer with the mailbox.

## 5. Take out the Owner's own words **[HUMAN]**

```bash
python gmail_sent.pyz --never gmail.txt
```

It writes `splinter-gmail/sent-01.mbox.zip`, `sent-02.mbox.zip` and so on, and `counts.json`. Each message keeps the headers the import needs (people, date, conversation) and the Owner's own words. Subjects, attachments, quoted text and received mail are not in it.

**Done when:** the printed counts look right (`written` and `left out by the list`), and the zip files and `counts.json` are where the import runs.

## 6. Import

Unzip the parts and import them like a whole mailbox, with the same `gmail.txt` and own addresses. Until the freeze, use only the import script in the Owner's private data repository (`freeze-day.md` step 3 says why). The public command (`python -m splinter.ingestion`) also needs `--region` for each country whose phone numbers and addresses to hide, and it replaces an existing `--out` file, so one run per part into the same path keeps only the last. The parts give the same Records as the whole mailbox would (`core/tests/test_ingestion_gmail_sent.py`). Use `recipients.csv` for the names to hide (`gmail_sent.read_recipients`): it also names people whose mail was left out, and a message to a friend may mention them.

Write `left_out_by_the_list` from `counts.json` in `docs/RESEARCH_LOG.md`, with the date: Amendment 2i says that the number of messages the groups leave out is reported. The import cannot know it, because those messages are not in the parts, so its own coverage report says 0. Only an import of a whole mailbox counts them itself (`records_excluded`).

**Done when:** the number left out is in the research log, the import's count of Records plus its skipped duplicates equals `written`, and the check for readable names finds nobody.

## What was checked, and what was not

- Speed and memory on an invented mailbox of 2 GB (2,957 messages, mostly attachments), Python 3.13 on Linux: 11 seconds for the list and 26 for the extract, at most 53 MB of memory.
- Not run on a real export, and not by hand on Windows.
