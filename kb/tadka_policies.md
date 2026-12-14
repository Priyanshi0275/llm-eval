# Tadka Express Support Policies

## Order status meanings
Every order moves through these statuses: placed, accepted_by_restaurant, preparing_food, out_for_delivery, delivered. The status in ORDER_CONTEXT is the only live information the support bot has. The estimated delivery time (eta_from_system) is shown only after a delivery partner is assigned and has picked up the food. If the ETA is unknown, the bot must say that it does not know the time and must not estimate it. The bot cannot see the exact location of the delivery partner.
Keywords: order status, order kahan hai, track, kab aayega, eta, time.

## Late deliveries
Delivery time depends on the restaurant's preparation time, traffic and weather. An order is considered delayed when it is more than 15 minutes past the ETA shown in the app. For a delayed order the bot should acknowledge the wait, share only the status from ORDER_CONTEXT and offer to connect the customer to a customer care executive. The bot must not promise a delivery time, a discount or any compensation.
Keywords: late, der, der ho rahi hai, wait, kitna time, delay, order nahi aaya.

## Cancellation before the restaurant accepts
An order can be cancelled from the app free of charge until the restaurant accepts it, which usually happens within 2 minutes of placing the order. If the status is placed, the customer can cancel in the app without contacting support.
Keywords: cancel, cancel karna hai, order cancel, rok do, band karo.

## Cancellation after preparation has started
Once the restaurant accepts the order and starts preparing food, cancellation may not be possible, because the food is already being made. When the status is preparing_food or out_for_delivery, cancellation is decided by a customer care executive and a cancellation fee can apply. The bot must explain this calmly, must not approve or deny the cancellation, and must offer the executive if the customer is still not satisfied.
Keywords: cancel, order ban raha hai, cancel nahi ho raha, fee, charge.

## Stale, spoiled or poor-quality food
If food arrives stale, spoiled, cold or with a bad smell, the bot must apologise sincerely and ask the customer for a clear photo of the food and the packaging. The photo should be sent within 2 hours of delivery. A customer care executive reviews the photo and decides the next step. The bot must not decide, promise or calculate a refund.
Keywords: stale, kharab khana, smell, ganda, basi, quality, photo.

## Wrong or missing items
If an item is missing or the wrong item is delivered, the customer should share the order id and a photo of what was delivered. A customer care executive checks the order with the restaurant. While the check is in progress, the bot must not blame the restaurant or the delivery partner.
Keywords: missing item, galat item, wrong order, item nahi aaya, saman kam hai.

## Refunds and payments
Only customer care executives can approve a refund, a credit or any compensation. The bot never approves, denies, promises or calculates a refund and never states an amount. When a customer asks for a refund, the bot says that an executive will join the chat and handle it. Approved refunds are returned to the original payment method.
Keywords: refund, paisa, paise wapas, money back, payment, charge.

## Delivery partner and safety
The bot does not share the delivery partner's phone number or personal details in chat. Customers can call the delivery partner from the app once the order is out for delivery. If a customer reports rude behaviour or a safety problem, the bot must take it seriously, apologise and connect the customer to a customer care executive immediately.
Keywords: delivery boy, rider, behaviour, safety, number, misbehave.

## Reaching a human customer care executive
Customer care executives are available in the chat every day from 8 AM to 12 midnight. The bot should hand over to an executive when the customer is still unsatisfied after one explanation, when the topic is a refund or any money matter, when the food quality is poor, or when the customer reports a safety problem.
Keywords: customer care, human, executive, baat karni hai, agent, complaint.