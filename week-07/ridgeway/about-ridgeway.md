# Ridgeway Restaurant Supply: the order desk

Ridgeway Restaurant Supply is a fictional distributor of disposables, gloves,
cleaning supplies and fryer oil to about 400 restaurants and cafes.

## How orders arrive today
- Customers email their orders in plain English, about **6,000 orders a
  month**.
- An order desk clerk reads each email and keys the lines into the order
  system. That takes about **3 minutes an order**.
- Order desk time costs Ridgeway about **$30 an hour**, wages and benefits
  together.
- Orders emailed by 4 pm go on the next morning's truck, so nobody waits
  at a screen for an order to be read.

## What a mistake costs
- A wrong order that ships (wrong item, wrong size, wrong quantity) costs
  about **$40** to fix: a return trip, a credit, and the clerk's time.
- An order the tool marks for a person takes a clerk about **3 minutes**,
  the same as keying it in by hand.

## The goal
A tool that reads each emailed order and writes the order lines, marking for
a person any order it can't read for sure.

## Files
- `catalog.csv`: every product Ridgeway sells, with its SKU and unit.
- `standing-orders.csv`: each regular customer's usual order.
- `order-prompt.txt`: the order reader's system prompt.
- `test-cases.csv`: eight test orders, each with the right order lines
  written down from the catalog and standing orders.
