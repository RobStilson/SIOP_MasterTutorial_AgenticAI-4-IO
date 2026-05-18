library(psych)
library(ggplot2)

set.seed(42)
n <- 400

gender <- sample(c("Male", "Female"), n, replace = TRUE, prob = c(0.55, 0.45))
race <- sample(c("White", "Black", "Hispanic", "Asian", "Other"), n, replace = TRUE,
               prob = c(0.55, 0.18, 0.14, 0.09, 0.04))

x1 <- round(rnorm(n, mean = 50, sd = 10))
x2 <- round(rnorm(n, mean = 50, sd = 10))
x3 <- round(rnorm(n, mean = 50, sd = 10))

x1 <- pmax(pmin(x1, 80), 20)
x2 <- pmax(pmin(x2, 80), 20)
x3 <- pmax(pmin(x3, 80), 20)

cr <- round(0.35 * x1 + 0.25 * x2 + 0.20 * x3 + rnorm(n, mean = 0, sd = 8))
cr <- pmax(pmin(cr, 100), 1)

d <- data.frame(gender, race, x1, x2, x3, cr)

tc <- (x1 + x2 + x3) / 3
cutoff <- quantile(tc, 0.60)
d$sel <- ifelse(tc >= cutoff, 1, 0)

alpha_data <- d[, c("x1", "x2", "x3")]
a <- alpha(alpha_data)
print(a$total$raw_alpha)

sr_ref <- mean(d$sel[d$race == "White"])

groups <- c("Black", "Hispanic", "Asian", "Other")
ai_res <- data.frame(group = groups, sr = NA, ratio = NA)

for (i in seq_along(groups)) {
  sr_g <- mean(d$sel[d$race == groups[i]])
  ai_res$sr[i] <- sr_g
  ai_res$ratio[i] <- sr_g / sr_ref
}

print(ai_res)

sr_m <- mean(d$sel[d$gender == "Male"])
sr_f <- mean(d$sel[d$gender == "Female"])
ratio_gend <- sr_f / sr_m
print(ratio_gend)

v1 <- cor(d$x1, d$cr)
v2 <- cor(d$x2, d$cr)
v3 <- cor(d$x3, d$cr)

print(c(v1, v2, v3))

m1 <- lm(cr ~ x1 + x2 + x3, data = d)
print(summary(m1))

p1 <- ggplot(d, aes(x = tc, y = cr)) +
  geom_point(alpha = 0.4) +
  geom_smooth(method = "lm", se = TRUE) +
  labs(x = "Total Composite", y = "Criterion Rating")

print(p1)

p2 <- ggplot(d, aes(x = race, y = cr, fill = race)) +
  geom_boxplot() +
  labs(x = "Race/Ethnicity", y = "Criterion Rating")

print(p2)

p3 <- ggplot(ai_res, aes(x = group, y = ratio)) +
  geom_bar(stat = "identity", fill = "steelblue") +
  geom_hline(yintercept = 0.80, linetype = "dashed", color = "red") +
  labs(x = "Group", y = "Adverse Impact Ratio")

print(p3)
