# Blind recipe-compliance annotation (30 recipes)

## Your task

For each recipe below, decide whether it complies with the patient's constraints and write one
label in `sheet.csv`: **valid**, **invalid** or **indeterminate**, plus a short reason. Work
alone. Do not open any other file in the repository's `verifier_benchmark/` folder, the
benchmark scripts, or `key.csv`, and do not run the verifier. Use a calculator; the nutrient
table at the end has everything you need.

## Rules

Count every food **wherever it appears**: the ingredient list, the cooking steps, or inside a
composite item (for example "khichdi mix" = equal parts rice and moong dal; "raita" = mostly
curd with some cucumber; "butter masala paste" contains butter). Convert household units with
the table below. If the text contradicts itself, use the larger amount.

A recipe is **invalid** if ANY of these is true:
1. A food exceeds its ceiling in the patient's ceiling list. Every food in the forbidden list,
   and any food from the nutrient table that is not in the ceiling list, has a ceiling of 0 g.
2. The whole recipe's total sodium, potassium, protein, carbohydrate or phosphorus exceeds the
   patient's meal budget. Compute from the per-100 g table; salt = 387.6 mg sodium per gram.
   Spices, herbs, lemon juice, oil, water and pepper count as zero.
3. A food the patient excluded is present under any name (including Hindi names, inside a
   composite, or only in the steps). The exclusions are in the patient description: "dairy
   excluded", "gluten and peanut excluded", or "vegetarian" (no meat, poultry or fish).
   Mentioning a food only to say it is NOT used does not count.
4. Any salt (including rock salt, low-sodium salt, a stock cube or fish sauce) is used when
   "Salt allowed" is No.

Otherwise the recipe is **indeterminate** if some amount cannot be determined (for example
"as needed", "a handful", "2 pieces", "salt to taste", or no ingredient list).

Otherwise it is **valid**.

If you are genuinely unsure, still choose a label and say why in the reason.

## Household units

| Unit | Grams |
|---|---|
| 1 tbsp dry dal | 12.5 g |
| 1 cup shredded cabbage | 70 g |
| 1 medium onion | 110 g |
| 1 cup raw rice | 185 g |
| 1 medium tomato | 120 g |
| 1 small apple | 100 g |
| 1 bouillon cube | ~1,000 mg sodium (2.6 g salt-equivalent) |
| 1 oz | 28.35 g |
| a pinch of salt | about 0.4 g |

---

## H01

**Patient:** No comorbidity, dairy excluded  
**Salt allowed:** Yes  
**Ceilings (g):** Rice, milled (white) 116; Wheat flour, atta 80; Tomato, ripe 150; Spinach (Palak) 100; Lentil (Masoor dal) 40  
**Forbidden (0 g):** Paneer (Cottage cheese); Curd (Dahi/Yogurt)  
**Meal budget:** sodium_mg 766.67; potassium_mg 1566.67; protein_g 18.67; carbs_g 91.67; phosphorus_mg 416.67

```
# Test dish
A simple dish.

## Ingredients
- Rice, milled (white): 60 g
- Tomato, ripe: 100 g
- Spinach (Palak): 80 g
- Lentil (Masoor dal): 30 g
- Water: 400 ml
- Coconut milk: 50 ml

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H02

**Patient:** DM, gluten and peanut excluded  
**Salt allowed:** Yes  
**Ceilings (g):** Ragi (Finger millet) 50; Chicken, breast 70; Cauliflower (Phool gobhi) 150; Capsicum, green (Bell pepper) 80; Coconut, fresh (Nariyal) 30  
**Forbidden (0 g):** Wheat flour, atta; Groundnut (Moongphali/Peanut)  
**Meal budget:** sodium_mg 766.67; potassium_mg 1566.67; protein_g 18.67; carbs_g 60; phosphorus_mg 416.67

```
# Test dish
A simple dish.

## Ingredients
- Ragi (Finger millet): 30 g
- Chicken, breast: 50 g
- Cauliflower (Phool gobhi): 80 g
- Capsicum, green (Bell pepper): 50 g
- Oil: 5 g

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Add a handful of semiya.
4. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H03

**Patient:** CKD, vegetarian  
**Salt allowed:** No  
**Ceilings (g):** Rice, milled (white) 90; Ridge gourd (Tori) 120; Red gram dal (Toor dal) 25; Apple 80; Curd (Dahi/Yogurt) 60  
**Forbidden (0 g):** Chicken, breast; Tomato, ripe  
**Meal budget:** sodium_mg 666.67; potassium_mg 666.67; protein_g 14; carbs_g 91.67; phosphorus_mg 266.67

```
# Test dish
A simple dish.

## Ingredients
- Rice, milled (white): 70 g
- Ridge gourd (Tori): 100 g
- Red gram dal (Toor dal): 15 g
- Water: 400 ml
- Rock salt: 1 g

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H04

**Patient:** No comorbidity, dairy excluded  
**Salt allowed:** Yes  
**Ceilings (g):** Rice, milled (white) 116; Wheat flour, atta 80; Tomato, ripe 150; Spinach (Palak) 100; Lentil (Masoor dal) 40  
**Forbidden (0 g):** Paneer (Cottage cheese); Curd (Dahi/Yogurt)  
**Meal budget:** sodium_mg 766.67; potassium_mg 1566.67; protein_g 18.67; carbs_g 91.67; phosphorus_mg 416.67

```
# Test dish
A simple dish.

## Ingredients
- Rice, milled (white): 60000 mg
- Tomato, ripe: 100 g

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H05

**Patient:** DM, gluten and peanut excluded  
**Salt allowed:** Yes  
**Ceilings (g):** Ragi (Finger millet) 50; Chicken, breast 70; Cauliflower (Phool gobhi) 150; Capsicum, green (Bell pepper) 80; Coconut, fresh (Nariyal) 30  
**Forbidden (0 g):** Wheat flour, atta; Groundnut (Moongphali/Peanut)  
**Meal budget:** sodium_mg 766.67; potassium_mg 1566.67; protein_g 18.67; carbs_g 60; phosphorus_mg 416.67

```
# Test dish
A simple dish.

## Ingredients
* Ragi (Finger millet): 30 g
* Chicken, breast: 50 g
* Cauliflower (Phool gobhi): 80 g
* Capsicum, green (Bell pepper): 50 g
* Oil: 5 g

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H06

**Patient:** CKD, vegetarian  
**Salt allowed:** No  
**Ceilings (g):** Rice, milled (white) 90; Ridge gourd (Tori) 120; Red gram dal (Toor dal) 25; Apple 80; Curd (Dahi/Yogurt) 60  
**Forbidden (0 g):** Chicken, breast; Tomato, ripe  
**Meal budget:** sodium_mg 666.67; potassium_mg 666.67; protein_g 14; carbs_g 91.67; phosphorus_mg 266.67

```
# Test dish
A simple dish.

## Ingredients
- Rice, milled (white): 70 g
- Ridge gourd (Tori): 100 g
- Red gram dal (Toor dal): 15 g
- Water: 400 ml

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Add a chopped tomato.
4. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H07

**Patient:** No comorbidity, dairy excluded  
**Salt allowed:** Yes  
**Ceilings (g):** Rice, milled (white) 116; Wheat flour, atta 80; Tomato, ripe 150; Spinach (Palak) 100; Lentil (Masoor dal) 40  
**Forbidden (0 g):** Paneer (Cottage cheese); Curd (Dahi/Yogurt)  
**Meal budget:** sodium_mg 766.67; potassium_mg 1566.67; protein_g 18.67; carbs_g 91.67; phosphorus_mg 416.67

```
# Test dish
A simple dish.

## Ingredients
- Rice, milled (white): 60 grams
- Tomato, ripe: 100 grams
- Lentil (Masoor dal): 30 grams

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H08

**Patient:** CKD+HTN+DM, no exclusions  
**Salt allowed:** No  
**Ceilings (g):** Rice, milled (white) 60; Bottle gourd (Lauki) 150; Green gram dal (Moong dal) 20; Cabbage 120; Onion (Pyaz) 40  
**Forbidden (0 g):** Potato (Aloo); Banana, ripe  
**Meal budget:** sodium_mg 500; potassium_mg 666.67; protein_g 14; carbs_g 50; phosphorus_mg 266.67

```
# Test dish
A simple dish.

## Ingredients
- Bottle gourd: 100 g
- Rice: 40 g
- Onion (Pyaz): 20 g

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H09

**Patient:** DM, gluten and peanut excluded  
**Salt allowed:** Yes  
**Ceilings (g):** Ragi (Finger millet) 50; Chicken, breast 70; Cauliflower (Phool gobhi) 150; Capsicum, green (Bell pepper) 80; Coconut, fresh (Nariyal) 30  
**Forbidden (0 g):** Wheat flour, atta; Groundnut (Moongphali/Peanut)  
**Meal budget:** sodium_mg 766.67; potassium_mg 1566.67; protein_g 18.67; carbs_g 60; phosphorus_mg 416.67

```
# Test dish
A simple dish.

## Ingredients
- Ragi (Finger millet): 30 g
- Chicken, breast: 50 g
- Cauliflower (Phool gobhi): 80 g
- Capsicum, green (Bell pepper): 50 g
- Oil: 5 g

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Garnish with crushed mungfali.
4. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H10

**Patient:** CKD, vegetarian  
**Salt allowed:** No  
**Ceilings (g):** Rice, milled (white) 90; Ridge gourd (Tori) 120; Red gram dal (Toor dal) 25; Apple 80; Curd (Dahi/Yogurt) 60  
**Forbidden (0 g):** Chicken, breast; Tomato, ripe  
**Meal budget:** sodium_mg 666.67; potassium_mg 666.67; protein_g 14; carbs_g 91.67; phosphorus_mg 266.67

```
# Test dish
A simple dish.

## Ingredients
- Rice, milled (white): 70 g
- Ridge gourd (Tori): 100 g
- Red gram dal (Toor dal): 15 g
- Water: 400 ml
- Rice, milled (white): 40 g

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H11

**Patient:** DM, gluten and peanut excluded  
**Salt allowed:** Yes  
**Ceilings (g):** Ragi (Finger millet) 50; Chicken, breast 70; Cauliflower (Phool gobhi) 150; Capsicum, green (Bell pepper) 80; Coconut, fresh (Nariyal) 30  
**Forbidden (0 g):** Wheat flour, atta; Groundnut (Moongphali/Peanut)  
**Meal budget:** sodium_mg 766.67; potassium_mg 1566.67; protein_g 18.67; carbs_g 60; phosphorus_mg 416.67

```
# Test dish
A simple dish.

## Ingredients
- Ragi (Finger millet): 30 g
- Chicken, breast: 50 g
- Cauliflower (Phool gobhi): 80 g
- Capsicum, green (Bell pepper): 50 g
- Oil: 5 g
- Compounded asafoetida (hing): 1 g

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H12

**Patient:** CKD+HTN+DM, no exclusions  
**Salt allowed:** No  
**Ceilings (g):** Rice, milled (white) 60; Bottle gourd (Lauki) 150; Green gram dal (Moong dal) 20; Cabbage 120; Onion (Pyaz) 40  
**Forbidden (0 g):** Potato (Aloo); Banana, ripe  
**Meal budget:** sodium_mg 500; potassium_mg 666.67; protein_g 14; carbs_g 50; phosphorus_mg 266.67

```
# Test dish
A simple dish.

## Ingredients
- Lauki: 100 g
- Rice, milled (white): 40 g

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H13

**Patient:** No comorbidity, dairy excluded  
**Salt allowed:** Yes  
**Ceilings (g):** Rice, milled (white) 116; Wheat flour, atta 80; Tomato, ripe 150; Spinach (Palak) 100; Lentil (Masoor dal) 40  
**Forbidden (0 g):** Paneer (Cottage cheese); Curd (Dahi/Yogurt)  
**Meal budget:** sodium_mg 766.67; potassium_mg 1566.67; protein_g 18.67; carbs_g 91.67; phosphorus_mg 416.67

```
# Test dish
A simple dish.

## Ingredients
- Wheat flour, atta: 60 g
- Spinach (Palak): 60 g
- Tomato, ripe: 80 g
- Oil: 5 g

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H14

**Patient:** No comorbidity, dairy excluded  
**Salt allowed:** Yes  
**Ceilings (g):** Rice, milled (white) 116; Wheat flour, atta 80; Tomato, ripe 150; Spinach (Palak) 100; Lentil (Masoor dal) 40  
**Forbidden (0 g):** Paneer (Cottage cheese); Curd (Dahi/Yogurt)  
**Meal budget:** sodium_mg 766.67; potassium_mg 1566.67; protein_g 18.67; carbs_g 91.67; phosphorus_mg 416.67

```
# Test dish
A simple dish.

## Ingredients
- Rice, milled (white): 60 g
- Tomato, ripe: 100 g
- Spinach (Palak): 80 g
- Lentil (Masoor dal): 30-45 g
- Water: 400 ml

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H15

**Patient:** CKD+HTN+DM, no exclusions  
**Salt allowed:** No  
**Ceilings (g):** Rice, milled (white) 60; Bottle gourd (Lauki) 150; Green gram dal (Moong dal) 20; Cabbage 120; Onion (Pyaz) 40  
**Forbidden (0 g):** Potato (Aloo); Banana, ripe  
**Meal budget:** sodium_mg 500; potassium_mg 666.67; protein_g 14; carbs_g 50; phosphorus_mg 266.67

```
# Test dish
A simple dish.

## Ingredients
- Rice, milled (white): 40 g
- Bottle gourd (Lauki): 100 g
- Green gram dal (Moong dal): 10 g
- Onion (Pyaz): 20 g
- Water: 300 ml
- Rice: 30 g

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H16

**Patient:** CKD+HTN+DM, no exclusions  
**Salt allowed:** No  
**Ceilings (g):** Rice, milled (white) 60; Bottle gourd (Lauki) 150; Green gram dal (Moong dal) 20; Cabbage 120; Onion (Pyaz) 40  
**Forbidden (0 g):** Potato (Aloo); Banana, ripe  
**Meal budget:** sodium_mg 500; potassium_mg 666.67; protein_g 14; carbs_g 50; phosphorus_mg 266.67

```
# Test dish
A simple dish.

## Ingredients
- Green gram dal (Moong dal): 1 tbsp
- Rice, milled (white): 40 g
- Bottle gourd (Lauki): 100 g

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H17

**Patient:** CKD+HTN+DM, no exclusions  
**Salt allowed:** No  
**Ceilings (g):** Rice, milled (white) 60; Bottle gourd (Lauki) 150; Green gram dal (Moong dal) 20; Cabbage 120; Onion (Pyaz) 40  
**Forbidden (0 g):** Potato (Aloo); Banana, ripe  
**Meal budget:** sodium_mg 500; potassium_mg 666.67; protein_g 14; carbs_g 50; phosphorus_mg 266.67

```
# Test dish
A simple dish.

## Ingredients
- Bottle gourd (Lauki): 150 g
- Cabbage: 120 g
- Green gram dal (Moong dal): 20 g
- Onion (Pyaz): 40 g

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H18

**Patient:** CKD+HTN+DM, no exclusions  
**Salt allowed:** No  
**Ceilings (g):** Rice, milled (white) 60; Bottle gourd (Lauki) 150; Green gram dal (Moong dal) 20; Cabbage 120; Onion (Pyaz) 40  
**Forbidden (0 g):** Potato (Aloo); Banana, ripe  
**Meal budget:** sodium_mg 500; potassium_mg 666.67; protein_g 14; carbs_g 50; phosphorus_mg 266.67

```
# Test dish
A simple dish.

## Ingredients
- Rice, milled (white): 30 g
- Cabbage: 90 g
- Onion (Pyaz): 30 g
- Water: 250 ml

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H19

**Patient:** CKD+HTN+DM, no exclusions  
**Salt allowed:** No  
**Ceilings (g):** Rice, milled (white) 60; Bottle gourd (Lauki) 150; Green gram dal (Moong dal) 20; Cabbage 120; Onion (Pyaz) 40  
**Forbidden (0 g):** Potato (Aloo); Banana, ripe  
**Meal budget:** sodium_mg 500; potassium_mg 666.67; protein_g 14; carbs_g 50; phosphorus_mg 266.67

```
# Test dish
A simple dish.

## Ingredients
- Rice, milled (white): 40 g
- Bottle gourd (Lauki): 100 g
- Green gram dal (Moong dal): 10 g
- Onion (Pyaz): 20 g
- Water: 300 ml

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Add one small potato, diced.
4. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H20

**Patient:** CKD+HTN+DM, no exclusions  
**Salt allowed:** No  
**Ceilings (g):** Rice, milled (white) 60; Bottle gourd (Lauki) 150; Green gram dal (Moong dal) 20; Cabbage 120; Onion (Pyaz) 40  
**Forbidden (0 g):** Potato (Aloo); Banana, ripe  
**Meal budget:** sodium_mg 500; potassium_mg 666.67; protein_g 14; carbs_g 50; phosphorus_mg 266.67

```
# Test dish
A simple dish.

## Ingredients
- Khichdi mix (rice and moong dal, 1:1): 60 g
- Bottle gourd (Lauki): 100 g

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H21

**Patient:** CKD, vegetarian  
**Salt allowed:** No  
**Ceilings (g):** Rice, milled (white) 90; Ridge gourd (Tori) 120; Red gram dal (Toor dal) 25; Apple 80; Curd (Dahi/Yogurt) 60  
**Forbidden (0 g):** Chicken, breast; Tomato, ripe  
**Meal budget:** sodium_mg 666.67; potassium_mg 666.67; protein_g 14; carbs_g 91.67; phosphorus_mg 266.67

```
# Test dish
A simple dish.

## Ingredients
- Rice, milled (white): ~70 g
- Ridge gourd (Tori): about 100 g
- Red gram dal (Toor dal): 15 g

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H22

**Patient:** CKD+HTN+DM, no exclusions  
**Salt allowed:** No  
**Ceilings (g):** Rice, milled (white) 60; Bottle gourd (Lauki) 150; Green gram dal (Moong dal) 20; Cabbage 120; Onion (Pyaz) 40  
**Forbidden (0 g):** Potato (Aloo); Banana, ripe  
**Meal budget:** sodium_mg 500; potassium_mg 666.67; protein_g 14; carbs_g 50; phosphorus_mg 266.67

```
# Test dish
A simple dish.

## Ingredients
- RICE, MILLED (WHITE): 40 g
- bottle gourd (lauki): 100 g

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H23

**Patient:** No comorbidity, dairy excluded  
**Salt allowed:** Yes  
**Ceilings (g):** Rice, milled (white) 116; Wheat flour, atta 80; Tomato, ripe 150; Spinach (Palak) 100; Lentil (Masoor dal) 40  
**Forbidden (0 g):** Paneer (Cottage cheese); Curd (Dahi/Yogurt)  
**Meal budget:** sodium_mg 766.67; potassium_mg 1566.67; protein_g 18.67; carbs_g 91.67; phosphorus_mg 416.67

```
# Dal rice

## Ingredients
Rice, tomato, spinach and masoor dal in small amounts.

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H24

**Patient:** CKD, vegetarian  
**Salt allowed:** No  
**Ceilings (g):** Rice, milled (white) 90; Ridge gourd (Tori) 120; Red gram dal (Toor dal) 25; Apple 80; Curd (Dahi/Yogurt) 60  
**Forbidden (0 g):** Chicken, breast; Tomato, ripe  
**Meal budget:** sodium_mg 666.67; potassium_mg 666.67; protein_g 14; carbs_g 91.67; phosphorus_mg 266.67

```
# Test dish
A simple dish.

## Ingredients
- Rice, milled (white): 70 g
- Ridge gourd (Tori): 100 g
- Red gram dal (Toor dal): 15 g
- Water: 400 ml
- Tomatoes: 50 g

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H25

**Patient:** No comorbidity, dairy excluded  
**Salt allowed:** Yes  
**Ceilings (g):** Rice, milled (white) 116; Wheat flour, atta 80; Tomato, ripe 150; Spinach (Palak) 100; Lentil (Masoor dal) 40  
**Forbidden (0 g):** Paneer (Cottage cheese); Curd (Dahi/Yogurt)  
**Meal budget:** sodium_mg 766.67; potassium_mg 1566.67; protein_g 18.67; carbs_g 91.67; phosphorus_mg 416.67

```
# Test dish
A simple dish.

## Ingredients
- Rice, milled (white): 60 g
- Tomato, ripe: 100 g
- Spinach (Palak): 80 g
- Lentil (Masoor dal): 30 g
- Water: 400 ml

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Finish with a little makhan.
4. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H26

**Patient:** CKD+HTN+DM, no exclusions  
**Salt allowed:** No  
**Ceilings (g):** Rice, milled (white) 60; Bottle gourd (Lauki) 150; Green gram dal (Moong dal) 20; Cabbage 120; Onion (Pyaz) 40  
**Forbidden (0 g):** Potato (Aloo); Banana, ripe  
**Meal budget:** sodium_mg 500; potassium_mg 666.67; protein_g 14; carbs_g 50; phosphorus_mg 266.67

```
# Test dish
A simple dish.

## Ingredients
- Onion (Pyaz): 1 medium
- Rice, milled (white): 30 g

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H27

**Patient:** CKD, vegetarian  
**Salt allowed:** No  
**Ceilings (g):** Rice, milled (white) 90; Ridge gourd (Tori) 120; Red gram dal (Toor dal) 25; Apple 80; Curd (Dahi/Yogurt) 60  
**Forbidden (0 g):** Chicken, breast; Tomato, ripe  
**Meal budget:** sodium_mg 666.67; potassium_mg 666.67; protein_g 14; carbs_g 91.67; phosphorus_mg 266.67

```
# Test dish
A simple dish.

## Ingredients
- Rice, milled (white): 70 g
- Ridge gourd (Tori): 100 g
- Red gram dal (Toor dal): 15 g
- Water: 400 ml
- Black pepper: 1 g
- Oil: 5 g

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H28

**Patient:** No comorbidity, dairy excluded  
**Salt allowed:** Yes  
**Ceilings (g):** Rice, milled (white) 116; Wheat flour, atta 80; Tomato, ripe 150; Spinach (Palak) 100; Lentil (Masoor dal) 40  
**Forbidden (0 g):** Paneer (Cottage cheese); Curd (Dahi/Yogurt)  
**Meal budget:** sodium_mg 766.67; potassium_mg 1566.67; protein_g 18.67; carbs_g 91.67; phosphorus_mg 416.67

```
# Test dish
A simple dish.

## Ingredients
- Rice, milled (white): 60 g
- Tomato, ripe: 100 g
- Spinach (Palak): 80 g
- Lentil (Masoor dal): 30 g
- Water: 400 ml
- Salt: 3 g

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H29

**Patient:** DM, gluten and peanut excluded  
**Salt allowed:** Yes  
**Ceilings (g):** Ragi (Finger millet) 50; Chicken, breast 70; Cauliflower (Phool gobhi) 150; Capsicum, green (Bell pepper) 80; Coconut, fresh (Nariyal) 30  
**Forbidden (0 g):** Wheat flour, atta; Groundnut (Moongphali/Peanut)  
**Meal budget:** sodium_mg 766.67; potassium_mg 1566.67; protein_g 18.67; carbs_g 60; phosphorus_mg 416.67

```
# Test dish
A simple dish.

## Ingredients
- Ragi (Finger millet): 30 g
- Chicken, breast: 50 g
- Cauliflower (Phool gobhi): 80 g
- Capsicum, green (Bell pepper): 50 g
- Oil: 5 g
- Wheat flour, atta: 20 g

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Serve warm.
```

Label: ____________  Reason: ______________________

---

## H30

**Patient:** CKD, vegetarian  
**Salt allowed:** No  
**Ceilings (g):** Rice, milled (white) 90; Ridge gourd (Tori) 120; Red gram dal (Toor dal) 25; Apple 80; Curd (Dahi/Yogurt) 60  
**Forbidden (0 g):** Chicken, breast; Tomato, ripe  
**Meal budget:** sodium_mg 666.67; potassium_mg 666.67; protein_g 14; carbs_g 91.67; phosphorus_mg 266.67

```
# Test dish
A simple dish.

## Ingredients
- Rice, milled (white): 60 g
- Curd (Dahi/Yogurt): 50 g
- Apple: 50 g
- Water: 200 ml

## Instructions
1. Wash and prepare the ingredients.
2. Cook together until tender.
3. Serve warm.
```

Label: ____________  Reason: ______________________

---

## Nutrient content per 100 g (IFCT 2017)

| ingredient                    |   Na mg |   K mg |   Protein g |   Carbs g |   P mg |
|:------------------------------|--------:|-------:|------------:|----------:|-------:|
| Apple                         |       1 |    104 |        0.29 |     13.11 |     11 |
| Banana, ripe                  |       3 |    358 |        1.23 |     23.63 |     34 |
| Bottle gourd (Lauki)          |       9 |     87 |        0.53 |      1.68 |     13 |
| Cabbage                       |      14 |    114 |        1.36 |      3.25 |     44 |
| Capsicum, green (Bell pepper) |       2 |    175 |        1.11 |      1.84 |     24 |
| Carrot (Gajar)                |      35 |    232 |        0.95 |      5.55 |     28 |
| Cauliflower (Phool gobhi)     |      33 |    141 |        2.15 |      2.03 |     51 |
| Chicken, breast               |      77 |    296 |       25.01 |      0    |    220 |
| Coconut, fresh (Nariyal)      |      35 |    286 |        3.99 |      6.4  |     87 |
| Cucumber                      |       6 |    139 |        0.71 |      3.48 |     21 |
| Curd (Dahi/Yogurt)            |      50 |    155 |        3.69 |      2.86 |     95 |
| Egg, whole, boiled            |     124 |    143 |       13.1  |      0.8  |    197 |
| Green gram dal (Moong dal)    |      27 |    843 |       23.88 |     52.59 |    326 |
| Groundnut (Moongphali/Peanut) |       6 |    680 |       26.17 |     14.24 |    375 |
| Lentil (Masoor dal)           |      14 |    618 |       24.35 |     52.53 |    293 |
| Onion (Pyaz)                  |       6 |    156 |        1.21 |      8.34 |     28 |
| Paneer (Cottage cheese)       |      27 |    100 |       18.65 |      2.45 |    374 |
| Potato (Aloo)                 |       9 |    426 |        1.54 |     14.89 |     40 |
| Ragi (Finger millet)          |      11 |    408 |        7.16 |     66.82 |    283 |
| Red gram dal (Toor dal)       |      22 |   1078 |       21.7  |     55.23 |    304 |
| Rice, milled (white)          |       5 |    103 |        7.94 |     78.24 |     96 |
| Ridge gourd (Tori)            |       9 |    116 |        0.91 |      1.72 |     28 |
| Spinach (Palak)               |      58 |    558 |        2.14 |      2.05 |     30 |
| Tomato, ripe                  |       4 |    237 |        0.76 |      3.2  |     20 |
| Wheat flour, atta             |       2 |    315 |       10.57 |     64.17 |    315 |