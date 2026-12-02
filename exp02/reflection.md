一、A、B测试成绩整理
| 指标 | A：随机初始化 | B：Word2Vec 初始化 |
|---|---|---|
| 最佳轮次 | 第 5 轮 | 第 4 轮 |
| 测试 Accuracy | 77.82% | 76.52% |
| 测试 Macro-F1 | 77.63% | 76.21% |
| 测试损失 | 0.4254 | 0.4653 |
| 混淆矩阵 | [436,58], [164,343] | [440,54], [181,326] |

Accuracy差值B-A=-0.013
Macro-F1差值B-A=-0.0142

结论：
模型A的Accuracy和Macro-F1更高




二、训练曲线分析
根据curves.png：

（1）两组训练损失均呈整体下降的趋势

（2）模型A的开发集Macro-F1稳步上升，模型B的开发集Macro-F1呈现前期上升、后期下降的趋势

（3）模型A在第5轮Macro-F1值最大，表现最好；模型B在第4轮Macro-F1值最大，表现最好


![训练曲线](curves.png)




三、基于评论的错误分析

评论1：A、B同时预测错误

真实标签：正面

A的预测：负面

B的预测：负面

评论：A different anime,"Mushi-shi is not your action-type anime; no giant robots or sword-wielding ninja or vampires. But I find myself returning to Mushi-shi more than I do the other anime series I own. So many series get placed on the shelf and not visited again except for one or two key episodes once I've watched it through to the end and know how everything turns out. But I return to each episode of Mushi-shi again and again, and find something new to appreciate in it each time. I'm not waiting anxiously for the next volume so I find out who lives/dies or how my favorite character fares: I'm anxiously waiting because this is a series that I enjoy every moment of every episode and enjoy it just as much the fifth time I view it as the first."

未登录词数：10

模型A、B可能被评论中频繁出现的but、以及一词多义的anxiously所混淆





评论2：模型A预测错误但模型B预测正确

真实标签：正面

A的预测：负面

B的预测：正面

评论：Good power and not too quiet.,"This fan is doing an excellent job of pulling in the cooler morning air into my house down here in hot Florida.It has much more power than the similarly priced and smaller fans that I have.Also, the adverising makes the claim that it's whisper quiet; Fortunately, that's not accurate. There is a strong smooth white noise that drowns out most of the extraneous and annoying noise in the house and outside.Honeywell used to make fans with this much power that were smaller and could be tilted and that costs around $15.00. Those were 5 star fans. The Lasko 3733 is a solid 4 star fan."

未登录词数：6




评论3：模型B预测错误但模型A预测正确

真实标签：负面

A的预测：负面

B的预测：正面

评论：its fiction/faction,"This account is a detailed first person, ground level view of a sniper on the eastern front. It reads EXACTLY like a Sven Hassel. This is achieved by the author making up the stories. He has, at most, met the sniper, Wacker, and got some brief outline stories of Wacker's actions. From these, he has written what he imagines it must have been like. He creates details and info that Wacker couldnt have known, and this pads the story out. So it is just as if Sven Hassel had written a story about wacker. God alone knows if theres ANY truth in it....maybe a few grains...Gripping, fast , trashy, hollywood war."

未登录词数：14






评论4：含多种情感

真实标签：负面

A的预测：正面

B的预测：正面

评论：Terrible image on this Synergy DVD!,"THE SLEEPING TIGER is a terrific film with a knockout performance by Dirk Bogarde in his first collaboration with director Joseph Losey.It deserves to be seen in a clear print. This Synergy Entertainment DVD and its smudgy print is a travesty. Do they preview these films before they sell them to unsuspecting buyers?If you can't play a reg. 2 DVD, pristine image from Optimum....... get the reg. 1 ""Dark Crimes - 50 Movie DVD Set"" from Mill Creek Entertainment under $12 for 50 films. Don't be put off by the ""50 movies"" bit. Their print of THE SLEEPING TIGER is as clear as you're going to get, and as good as the Optimum. I stumbled on this great find and was amazed. It's also available through some interlibrary loans so you can check it yourself.Good luck."

未登录词数：14

1.作者表达了对电影和其他DVD的称赞以及对SynergyDVD画质的不满，模型A、B可能被评论中"terric""knockout performance"混淆，误判为正面

2.此外，对于表达多种情感的评论，二元分类“正面/负面”显然不够，可能需要多标签分类和预测多标签的相关训练，该问题不能简单以“是或否”定义。





评论5：未登录词oov_count较多

真实标签：正面

A的预测：负面

B的预测：负面

评论："A Grand Gripping Tale of ""Uplift,"" Treachery, and Heroism","Readable -- perhaps compulsively so -- tale of a far future when all-too-human motives appear in ""uplifted"" dolphins and apes (who, with suitable vast volumes of water for the dolphins and their ilk, serve with human beings aboard starships). A slam-bang ending. Concepts to ponder (but when did SciFi lack CONCEPTS?) and characters -- especially the ""uplifted"" species -- rendered with a rare degree of density and fascination. Brin's best. Does NOT need the rest of the Uplift Trilogy (and may fare better in the reader's memory WITHOUT it)"

未登录词数：20

可能原因：

1.拼写错误,如:实验1词表中的olny,reccommend

2.4,999条训练评论有限



四、现场预测
自选评论1："The camera is excellent, but the charger stopped working after two days, so I would not recommend this product."

评论整体情感：转折+负面

预测结果：

A_random negative {'negative': 0.952, 'positive': 0.048}

B_word2vec negative {'negative': 0.9303, 'positive': 0.0697}


模型A、B均成功处理了but前后的情感转折变化



自选评论2："Great, another charger that stopped working after two days."

评论整体情感：反讽+负面

预测结果:

A_random positive {'negative': 0.3736, 'positive': 0.6264}

B_word2vec positive {'negative': 0.4058, 'positive': 0.5942}

模型A、B可能将强褒义词Great当成了positive元素输出，依赖局部特征的卷积网络在此处未充分结合语境义。