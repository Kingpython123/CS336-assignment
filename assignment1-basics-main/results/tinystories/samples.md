# 生成样例

模型: 22.70 M 参数, TinyStories 上训练 5000 步, 最终验证损失 1.728 (困惑度 5.63)。

## 默认采样 (temperature 0.8, top_p 0.95)

**Prompt:** `Once upon a time, there was a little girl named Lily`

> Once upon a time, there was a little girl named Lily. She loved to play in her garden. One sunny day, she went to the garden to pick flowers. She saw a big, red apple.
>
> Lily picked the apple and took a bite. It was so sweet and juicy. She shared it with her friends. They all loved it and said it was yummy.
>
> After that, Lily and her friends played in the garden. They ate and ate, and soon it was time for bed. They were very happy and had a great day.

这一段是模型主动生成 `<|endoftext|>` 结束的, 不是被 token 上限截断。

## 温度与 top-p 的影响

同一个 prompt (`The dog saw a ball`) 和随机种子, 只改采样参数:

### temperature 0.1, top_p 1.0 —— 保守但套路化

> The dog saw a ball and ran towards it. He wanted to play with the ball. He jumped and tried to get the ball. But the ball was too big and heavy. Tim was sad.
>
> Then, a nice girl named Sue came to the park. She saw Tim and the dog. Sue said, "I can help you, Tim!" Sue was happy. She said, "Thank you, Tim!" They played with the ball together.

### temperature 1.5, top_p 1.0 —— 完全崩坏

> The dog saw a ball and ran towards it. sunglasses At chalks its� were lay aheady mix the sight of the ball itsts.ucture, strollell could seeW gardensk Everything chickens coins trains frame appeared!

高温把词表长尾抬起来了, 采到无关词后错误在自回归过程中不断累积放大。

### temperature 1.5, top_p 0.4 —— 有创意且可控

> The dog saw a ball and ran towards it. The blue ball looked like a treat.
>
> Amy wanted to play with the blue ball. She tried to strike the ball with her paw, but it was too high. The blue ball went flying in the air.
>
> Amy's friend, Tim, saw her looking sad. He asked, "Why are you sad, Amy?" Amy said, "I want to see the sun, but I am too weak." Tim had an idea. He found a stick and tied it

结论: 温度和 top-p 是叠加关系而非互相抵消。高温下 top_p=0.9 仍然救不回来, 因为分布被抹平后
"累积到 0.9" 需要囊括上千个候选; 必须把 p 压到 0.4 左右才能砍掉长尾。

## 训练进度对比 (temperature 0.8, top_p 0.95, 同一种子)

**Prompt:** `Once upon a time, there was a cat`

### 第 1000 步 (验证损失 2.179)

> Once upon a time, there was a cat named Kitty. Kitty was not a toy. She always listened to her toy doctor. One day, she saw a big cat in her yard. The cat was moving and scary. Kitty wanted to see what was inside the house. She ran to the house and asked her friend, Doggy, "Do you want to play with me?"
>
> Bunny was scared, but she did not want to be a

角色名字前后不一致 (Kitty -> Doggy -> Bunny), 句子之间的因果关系也很跳跃。

### 第 5000 步 (验证损失 1.728)

> Once upon a time, there was a cat named Tom. Tom was not like other cats. He liked to play and run all day. One day, Tom was playing with a ball when he heard a tiny voice.
>
> "Hello, I am Tom. Do you want to play?" Tom asked. The voice answered, "Yes, I am Tom. I am sad because I am sad."
>
> Tom wanted to help Tom. He had

句式更流畅, 对话格式正确, 但仍有实体混淆 (把对话双方都命名为 Tom)。这是小模型的典型局限:
局部通顺、全局失忆, 注意力能维持几十个 token 的一致性但撑不住整段的实体追踪。
