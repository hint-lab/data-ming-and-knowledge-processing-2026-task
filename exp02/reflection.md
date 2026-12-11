结果：

两组模型的结果非常接近，A为 0.7952，B为0.8002，仅相差0.5%。训练曲线上，A于第四轮达到最好，第五轮出现回落，B则一直上升。

一方面，实验一的词向量本身信息有限，good和bad的相似度是 0.85，随机词对的平均值也有0.67，以此为基础的初始化得到的信息不多，另一方面，0.5%可能只是初始随机种子选取带来的噪声误差。此外，B在第五轮仍未收敛，依然有上升空间，故而何者更优可能更多取决于训练预算，而不是初始化。

出于验证结论的目的，我在AI协作的条件下作了额外的验证测试。

通过计算准确率的95%置信区间，得出A是[0.769, 0.819]，B是[0.774, 0.824]，两段区间几乎完全重叠。逐条配对统计，725条评论两边都判对，129条评论都判错，只76 条评论有判B对，71条只有A对，通过卡方检验得到，χ² = 0.11，p = 0.74。最后使用43–46作为初始种子重跑，结果发现B只在42 这一个种子上表现更优。因此，关于0.5%是噪声判断极大概率成立。

把轮数从5加到10后，A 在第九轮达到最高0.8222，B在第八轮达到0.8112，在十轮尺度上，A最好又比B高1.1%。说明训练轮数确实可以作为一大影响因素。




错误样本：

	“This pump works, but is loud enough to wake up the entire house.”被A判为正面。卷积窗口只有 3 到 5 个词，它只能看见but和not，无法把握但是之后才是结论以及not 否定的内容。

	标题：“good for small children”，正文：“i found this book pretty dull. i guess if i were 9 or 10, it would be more interesting. it is, however, easy to understand.”B被标题里的good误导，将本条评论判为负面。

	“Excelente reloj! Es un reloj fantastico tal cual se puede observar en su descripción. … Sinceramente, la mejor relación precio/calidad.”AB均判负。实验一的词表只有英文词，这条西班牙语评论全落在词表外，对模型来说几乎无法理解。

	标题：“Not just a children's book!”，正文“I'm appalled by some of the more literal and snotty reviews for this wonderful book … BTW somehow the 1 star above appeared & isn't my real opinion- it's 5 stars all the way.”AB均判正。本条属于数据本身的问题，标签本身是错的，模型判为正面是正确的。

	“Mushi-shi is not your action-type anime; no giant robots or sword-wielding ninja or vampires. But I find myself returning to Mushi-shi more than I do the other anime series I own.”“Mushi-shi is not your action-type anime; no giant robots or sword-wielding ninja or vampires. But I find myself returning to Mushi-shi more than I do the other anime series I own.”AB均判负。前半句连续出现大量否定词，盖过了后半部分的肯定，暴露出局部窗口能在遇到否定+转折的组合语义时的弊端。

README中新评论：“The screen is very clear, but the battery life is terrible”AB判负，A的把握是 0.67，B为0.60。








